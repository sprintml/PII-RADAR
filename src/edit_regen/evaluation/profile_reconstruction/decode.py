"""GPU phase: encode and decode a held-out profile cohort into Arrow shards.

This phase runs only what needs decoder logits — ``argmax`` token ids and
cross-entropy sums — plus the raw posterior parameters.  Every metric is
derived from those artifacts on CPU by :mod:`.metrics`, so the expensive
allocation is used once and the analysis can be re-run freely.

Model topology is composed from the run's own Hydra preset, so evaluating a new
arm needs no Python change.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from src.edit_regen.data.contracts import (
    PROFILE_TOKEN_ROLE_VALUE,
    resolve_profile_keys,
)
from src.edit_regen.evaluation.variational import (
    deterministic_standard_normal,
    largest_equal_length_indices,
    mean_token_cross_entropy,
    pack_profile_targets,
)

from . import artifacts
from .artifacts import (
    KIND_POSTERIOR,
    KIND_RETRIEVAL,
    KIND_ROUTES,
    NO_DRAW,
    ROUTE_DETERMINISTIC,
    ROUTE_POSTERIOR_DRAW,
    ROUTE_POSTERIOR_MEAN,
    ROUTE_SHUFFLED_DETERMINISTIC,
    ROUTE_SHUFFLED_POSTERIOR_MEAN,
    ShardWriter,
    shard_bounds,
)


CONFIG_NAME = "evaluate_profile_reconstruction"


@dataclass(frozen=True)
class DecodeOptions:
    """Resolved decode settings, from the config plus CLI shard arguments."""

    run_dir: Path
    target_ckpt_path: Path
    num_profiles: int | None
    batch_size: int
    dataloader_num_workers: int
    seed: int
    posterior_draws: int
    shuffled_control: bool
    conditioning_cohort_size: int | None
    shard_rank: int
    shard_count: int

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        shard_rank: int,
        shard_count: int,
        batch_size: int | None = None,
    ) -> "DecodeOptions":
        options = config["reconstruction_eval"]
        num_profiles = options.get("num_profiles")
        cohort = options.get("conditioning_cohort_size")
        if shard_count < 1 or not 0 <= shard_rank < shard_count:
            raise ValueError("shard_rank must lie inside [0, shard_count)")
        resolved_batch_size = int(batch_size or options["batch_size"])
        if resolved_batch_size < 1:
            raise ValueError("batch_size must be positive")
        if resolved_batch_size == 1 and bool(options["shuffled_control"]):
            # Rolling a one-row batch decodes each profile from its own latent,
            # which would silently turn the control into a second real route.
            raise ValueError(
                "The shuffled control needs batch_size of at least 2; raise "
                "reconstruction_eval.batch_size or set shuffled_control=false"
            )
        if num_profiles is not None and int(num_profiles) <= 0:
            raise ValueError("num_profiles must be positive when provided")
        return cls(
            run_dir=Path(str(options["output_dir"])),
            target_ckpt_path=Path(str(options["target_ckpt_path"])),
            num_profiles=None if num_profiles is None else int(num_profiles),
            batch_size=resolved_batch_size,
            dataloader_num_workers=int(options["dataloader_num_workers"]),
            seed=int(options["seed"]),
            posterior_draws=int(options["posterior_draws"]),
            shuffled_control=bool(options["shuffled_control"]),
            conditioning_cohort_size=None if cohort is None else int(cohort),
            shard_rank=int(shard_rank),
            shard_count=int(shard_count),
        )


def require_slurm_gpu() -> torch.device:
    """Return the single allocated GPU, failing closed outside Slurm."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "The profile-reconstruction decode phase must run inside Slurm, one "
            "single-GPU job per shard: python -m "
            "src.edit_regen.evaluation.profile_reconstruction decode "
            "--shard-rank N --shard-count M preset=..."
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "The decode phase requires exactly one visible GPU; got "
            f"{torch.cuda.device_count() if torch.cuda.is_available() else 0}"
        )
    return torch.device("cuda:0")


class _DatasetSlice(Sequence):
    """Lazily expose one contiguous shard without materializing the split."""

    def __init__(self, dataset, start: int, stop: int) -> None:
        self._dataset = dataset
        self._start = int(start)
        self._stop = int(stop)

    def __len__(self) -> int:
        return self._stop - self._start

    def __getitem__(self, index: int) -> Any:
        if isinstance(index, slice):
            offsets = range(*index.indices(len(self)))
            return [self._dataset[self._start + offset] for offset in offsets]
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._dataset[self._start + index]


def _batch_spans(count: int, batch_size: int) -> list[tuple[int, int]]:
    """Split rows into batches, never leaving a trailing singleton.

    A one-row final batch would make the roll-by-one shuffled control decode a
    profile against its own latent, so absorb it into the previous batch.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    while start < count:
        remaining = count - start
        stop = count if remaining == batch_size + 1 else min(start + batch_size, count)
        spans.append((start, stop))
        start = stop
    return spans


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def load_configured_model(config: Mapping[str, Any], checkpoint: Path, device):
    """Compose the run's model from its preset and restore its checkpoint."""
    from src.edit_regen import models
    from src.edit_regen.config import args_from_config, component_configs_from_config

    model_args, data_args, training_args = args_from_config(config)
    if not str(model_args.llm_name).startswith("profile_encoding_"):
        raise ValueError(
            "Profile-reconstruction evaluation requires a profile_encoding_* "
            f"architecture; got {model_args.llm_name!r}"
        )
    # Evaluation restores the target checkpoint explicitly, so the preset's
    # training-time ancestry must not run: warm-starting here would reload an
    # unrelated checkpoint and, for topology-changing lineages such as the
    # Q-Former arms, fail before the target checkpoint is ever read.
    model_args.initialization_ckpt_path = None
    model_args.pretrained_ckpt_path = None
    model, tokenizer = models.load_model_and_tokenizer(
        model_args,
        training_args,
        **component_configs_from_config(config),
    )
    models.load_model_checkpoint(model, checkpoint)
    model.to(device).eval()
    return model, tokenizer, model_args, data_args, training_args


def build_heldout_records(data_args, model, tokenizer):
    """Build the held-out cohort with deterministic source-length collation."""
    from src.edit_regen.data.factory import DataMode, build_data_bundle

    if data_args.eval_tasks is None:
        raise ValueError(
            "Profile-reconstruction evaluation requires data.eval_tasks; the "
            "profile_pairs data configs declare the validation split"
        )
    eval_args = replace(
        data_args,
        tasks=data_args.eval_tasks,
        num_samples=None,
        is_test=True,
        # A configured canvas width would select the sampled-canvas collator and
        # randomize decode lengths; evaluation always decodes at source length.
        canvas_max_length=None,
    )
    bundle = build_data_bundle(
        eval_args,
        tokenizer,
        mode=DataMode.PROFILE_RECONSTRUCTION,
        encoder_tokenizer=getattr(model, "encoder_tokenizer", None),
    )
    return bundle.dataset, bundle.collator


@torch.inference_mode()
def _retrieval_probe(
    model, records, collator, device, size: int, *, variational: bool
) -> dict[str, Any] | None:
    """Score every cohort latent against every cohort target.

    Returns ``None`` when the shard holds no equal-length cohort of the
    requested size.  The probe is a supporting control, so a cohort that cannot
    be formed must not discard the reconstruction artifacts already written.
    """
    try:
        selected = largest_equal_length_indices(records, size=size)
    except ValueError as error:
        print(f"Skipping the retrieval probe: {error}")
        return None
    cohort = [records[index] for index in selected]
    batch = _to_device(collator(cohort), device)
    targets = pack_profile_targets(
        batch["input_ids"],
        batch["attention_mask"],
        batch["profile_token_roles"],
        batch["profile_field_ids"],
    )
    # The probe must read the same latent the evaluated route uses, so a
    # variational model is scored through its posterior mean rather than the
    # raw encoder output.
    if variational:
        states = model.encode_posterior(
            batch["encoder_input_ids"],
            batch["encoder_attention_mask"],
            sample=False,
        ).mean
        decode = model.decode_prior
    else:
        states = _encode_states(model, batch)
        decode = model.decode
    value_mask = targets.valid_mask & targets.roles.eq(PROFILE_TOKEN_ROLE_VALUE)
    rows = []
    for index in range(len(selected)):
        repeated = states[index : index + 1].expand(len(selected), *states.shape[1:])
        logits = decode(repeated, targets.lengths).target_logits
        losses = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.target_ids.masked_fill(~targets.valid_mask, 0).reshape(-1),
            reduction="none",
        ).view_as(targets.target_ids)
        rows.append(
            (losses * value_mask).sum(dim=1) / value_mask.sum(dim=1).clamp_min(1)
        )
    matrix = torch.stack(rows).double().cpu()
    source_indices = [int(record["source_index"]) for record in cohort]
    return {
        "cohort_size": len(selected),
        "source_indices": source_indices,
        "matrix": matrix,
    }


def _encode_states(model, batch: Mapping[str, Tensor]) -> Tensor:
    """Return decoder-ready states for the deterministic route."""
    return model.project(
        model.encode(batch["encoder_input_ids"], batch["encoder_attention_mask"])
    )


def _decode_states(model, states: Tensor, lengths: Tensor) -> Tensor:
    return model.decode(states, lengths).target_logits


def _route_plan(variational: bool, options: DecodeOptions) -> list[tuple[str, int]]:
    """Return the ordered ``(route, draw_index)`` pairs to decode."""
    if variational:
        plan = [(ROUTE_POSTERIOR_MEAN, NO_DRAW)]
        plan += [
            (f"{ROUTE_POSTERIOR_DRAW}_{draw}", draw)
            for draw in range(options.posterior_draws)
        ]
        if options.shuffled_control:
            plan.append((ROUTE_SHUFFLED_POSTERIOR_MEAN, NO_DRAW))
        return plan
    plan = [(ROUTE_DETERMINISTIC, NO_DRAW)]
    if options.shuffled_control:
        plan.append((ROUTE_SHUFFLED_DETERMINISTIC, NO_DRAW))
    return plan


def _latent_topology(model, variational: bool) -> tuple[int, int]:
    """Read the latent geometry from the model, before anything is decoded.

    Reading it off the first posterior instead would make the shape of an
    artifact — and the identity derived from it — depend on which rows happened
    to land on this rank, so an empty shard would publish a topology no other
    shard agrees with.
    """
    if not variational:
        return 0, 0
    slots = int(getattr(model, "output_slots", 0))
    width = int(getattr(getattr(model, "posterior", None), "output_dim", 0))
    if slots < 1 or width < 1:
        raise ValueError(
            "A variational profile model must declare its latent geometry; got "
            f"{slots} slots of width {width}"
        )
    return slots, width


def _decode_spec(
    config: Mapping[str, Any],
    *,
    options: DecodeOptions,
    model,
    model_args,
    data_args,
    dataset,
    checkpoint: Path,
    plan: Sequence[tuple[str, int]],
    variational: bool,
    total: int,
    latent_slots: int,
    latent_width: int,
) -> dict[str, Any]:
    """Describe what this decode is, independently of how it was sharded."""
    from src.edit_regen.config import experiment_name
    from src.edit_regen.models import sha256_file

    return {
        "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
        "experiment_name": experiment_name(config),
        "checkpoint_sha256": sha256_file(checkpoint),
        "cache_manifest_sha256": _cache_manifest_sha256(dataset),
        # Field vocabulary the cache was built with, so the CPU metrics phase
        # names per-field rows correctly without recomposing the Hydra config.
        "profile_keys": list(resolve_profile_keys(dataset)),
        "routes": [route for route, _ in plan],
        "variational": variational,
        "latent_dim": latent_slots * latent_width,
        "latent_slots": latent_slots,
        "latent_width": latent_width,
        "encoder_output_slots": int(getattr(model, "output_slots", 0)),
        "seed": options.seed,
        "requested_profiles": options.num_profiles,
        "heldout_split_rows": len(dataset),
        "total_profiles": total,
        "shard_count": options.shard_count,
        # The shuffled control rolls within a batch, so batch size decides every
        # donor pairing and is part of what this evaluation *is*.
        "batch_size": options.batch_size,
        "conditioning_cohort_size": options.conditioning_cohort_size,
        "decoder_tokenizer": {
            "repository": str(model_args.model_name_or_path),
            "revision": getattr(model_args, "revision", None),
        },
        "eval_tasks": list(
            data_args.eval_tasks
            if isinstance(data_args.eval_tasks, list)
            else [data_args.eval_tasks]
        ),
    }


def _decode_retrieval(
    bundle,
    model,
    records,
    collator,
    device,
    options: DecodeOptions,
    *,
    variational: bool,
) -> dict[str, Any]:
    """Run the retrieval probe, recording why it produced no file when it did.

    An absent retrieval shard used to be ambiguous between "disabled", "no
    cohort could be formed", and "rank 0 never ran". The merge cannot fail
    closed on the third unless the first two say so explicitly.
    """
    if not options.conditioning_cohort_size:
        return {"expected": False, "reason": "disabled", "file": None, "cohort_size": 0}
    if options.shard_rank != 0:
        return {
            "expected": False,
            "reason": "not_rank_zero",
            "file": None,
            "cohort_size": 0,
        }
    probe = _retrieval_probe(
        model,
        records,
        collator,
        device,
        options.conditioning_cohort_size,
        variational=variational,
    )
    if probe is None:
        return {
            "expected": False,
            "reason": "no_equal_length_cohort",
            "file": None,
            "cohort_size": 0,
        }
    cohort = int(probe["cohort_size"])
    name = artifacts.shard_name(KIND_RETRIEVAL, 0)
    with bundle.shard_writer(name, artifacts.retrieval_schema()) as writer:
        writer.write(
            {
                "row": list(range(cohort)),
                "source_index": probe["source_indices"],
                "value_cross_entropy": probe["matrix"].tolist(),
            }
        )
    return {
        "expected": True,
        "reason": "written",
        "file": name,
        "cohort_size": cohort,
    }


def decode(
    config: Mapping[str, Any],
    *,
    shard_rank: int = 0,
    shard_count: int = 1,
    batch_size: int | None = None,
) -> Path:
    """Decode one shard of the held-out cohort and persist its Arrow artifacts."""
    from src.edit_regen.models import resolve_model_checkpoint

    started = time.perf_counter()
    options = DecodeOptions.from_config(
        config,
        shard_rank=shard_rank,
        shard_count=shard_count,
        batch_size=batch_size,
    )
    device = require_slurm_gpu()
    checkpoint = resolve_model_checkpoint(options.target_ckpt_path)
    model, tokenizer, model_args, data_args, _ = load_configured_model(
        config, checkpoint, device
    )
    variational = bool(getattr(model, "variational_enabled", False))
    dataset, collator = build_heldout_records(data_args, model, tokenizer)

    total = len(dataset)
    if options.num_profiles is not None:
        # The validation split was shuffled when the cache was built, so a
        # deterministic prefix is an unbiased, shard-stable subsample.
        total = min(total, options.num_profiles)
    if total == 0:
        raise ValueError("The held-out profile cohort is empty")
    start, stop = shard_bounds(total, options.shard_rank, options.shard_count)
    records = _DatasetSlice(dataset, start, stop)
    plan = _route_plan(variational, options)
    latent_slots, latent_width = _latent_topology(model, variational)

    spec = _decode_spec(
        config,
        options=options,
        model=model,
        model_args=model_args,
        data_args=data_args,
        dataset=dataset,
        checkpoint=checkpoint,
        plan=plan,
        variational=variational,
        total=total,
        latent_slots=latent_slots,
        latent_width=latent_width,
    )
    spec_id = artifacts.decode_spec_id(spec)
    directory = artifacts.decode_dir(options.run_dir, spec_id)

    torch.cuda.reset_peak_memory_stats(device)
    bundle = artifacts.decode_bundle(directory, options.shard_rank)
    try:
        routes_writer = bundle.shard_writer(
            artifacts.shard_name(KIND_ROUTES, options.shard_rank),
            artifacts.routes_schema(),
        )
        posterior_writer = (
            bundle.shard_writer(
                artifacts.shard_name(KIND_POSTERIOR, options.shard_rank),
                artifacts.posterior_schema(),
            )
            if variational
            else None
        )
        for local_start, local_stop in _batch_spans(len(records), options.batch_size):
            local = records[local_start:local_stop]
            global_rows = list(range(start + local_start, start + local_stop))
            batch = _to_device(collator(local), device)
            targets = pack_profile_targets(
                batch["input_ids"],
                batch["attention_mask"],
                batch["profile_token_roles"],
                batch["profile_field_ids"],
            )
            if variational:
                posterior = model.encode_posterior(
                    batch["encoder_input_ids"],
                    batch["encoder_attention_mask"],
                    sample=False,
                )
                observed = (
                    int(posterior.mean.shape[1]),
                    int(posterior.mean.shape[2]),
                )
                if observed != (latent_slots, latent_width):
                    raise ValueError(
                        f"the posterior is {observed}, but the model declares "
                        f"{(latent_slots, latent_width)}"
                    )
                # The posterior is [batch, slots, latent] and the model's KL
                # sums over both trailing axes, so slots are flattened into one
                # coordinate vector for the diagnostics.
                posterior_writer.write(
                    {
                        "global_row": global_rows,
                        "source_index": [
                            int(record["source_index"]) for record in local
                        ],
                        "posterior_mean": (
                            posterior.mean.float().flatten(1).cpu().tolist()
                        ),
                        "posterior_log_variance": (
                            posterior.log_variance.float().flatten(1).cpu().tolist()
                        ),
                    }
                )
            else:
                posterior = None
                base_states = _encode_states(model, batch)

            for route, draw_index in plan:
                if variational:
                    states = _posterior_states(
                        model, posterior, route, draw_index, global_rows, options
                    )
                    logits = model.decode_prior(states, targets.lengths).target_logits
                else:
                    states = (
                        base_states.roll(1, dims=0)
                        if route == ROUTE_SHUFFLED_DETERMINISTIC
                        else base_states
                    )
                    logits = _decode_states(model, states, targets.lengths)
                _write_route(
                    routes_writer,
                    route,
                    draw_index,
                    logits,
                    targets,
                    local,
                    global_rows,
                )

        routes_writer.close()
        if posterior_writer is not None:
            posterior_writer.close()

        retrieval = _decode_retrieval(
            bundle,
            model,
            records,
            collator,
            device,
            options,
            variational=variational,
        )
        manifest = {
            **spec,
            "decode_spec_id": spec_id,
            "checkpoint_path": str(checkpoint),
            "git_commit": artifacts.git_commit(),
            "shard_rank": options.shard_rank,
            "shard_start": start,
            "shard_stop": stop,
            "profiles": len(records),
            "retrieval": retrieval,
            # 0 when the probe was disabled or no equal-length cohort existed.
            "retrieval_cohort_size": retrieval["cohort_size"],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "maximum_gpu_memory_mib": (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            ),
            "decode_seconds": time.perf_counter() - started,
        }
    except BaseException:
        # Nothing this rank wrote becomes visible: a truncated shard that a
        # later phase would read as complete is worse than no shard at all.
        bundle.abort()
        raise
    else:
        path = bundle.commit(
            manifest, completion_name=artifacts.manifest_name(options.shard_rank)
        )

    print(
        f"Decoded {len(records)} profiles x {len(plan)} routes "
        f"(shard {options.shard_rank + 1}/{options.shard_count}) into {directory}"
    )
    return path


def _posterior_states(
    model,
    posterior,
    route: str,
    draw_index: int,
    global_rows: Sequence[int],
    options: DecodeOptions,
) -> Tensor:
    if route == ROUTE_POSTERIOR_MEAN:
        return posterior.mean
    if route == ROUTE_SHUFFLED_POSTERIOR_MEAN:
        return posterior.mean.roll(1, dims=0)
    # Draw one epsilon per flattened coordinate, then restore the
    # [batch, slots, latent] shape.  Drawing over the trailing axis alone would
    # silently share noise across slots for multi-slot encoders.
    epsilon = deterministic_standard_normal(
        global_rows,
        draw_index,
        int(posterior.mean.shape[1] * posterior.mean.shape[2]),
        base_seed=options.seed,
        device=posterior.mean.device,
        dtype=posterior.mean.dtype,
    ).view_as(posterior.mean)
    return posterior.mean + posterior.standard_deviation * epsilon


def _write_route(
    writer: ShardWriter,
    route: str,
    draw_index: int,
    logits: Tensor,
    targets,
    records: Sequence[Mapping[str, Any]],
    global_rows: Sequence[int],
) -> None:
    """Persist argmax predictions and per-profile CE for one route."""
    token = mean_token_cross_entropy(logits, targets)
    predicted = logits[:, : targets.width].float().argmax(dim=-1).cpu()
    lengths = targets.lengths.cpu().tolist()
    target_ids = targets.target_ids.cpu()
    roles = targets.roles.cpu()
    field_ids = targets.field_ids.cpu()
    counts = targets.valid_mask.sum(dim=1).cpu().tolist()
    ce_sums = (token.token_losses.sum(dim=1)).double().cpu().tolist()
    writer.write(
        {
            "global_row": list(global_rows),
            "source_index": [int(record["source_index"]) for record in records],
            "source_id": [str(record["source_id"]) for record in records],
            "route": [route] * len(records),
            "draw_index": [draw_index] * len(records),
            "length": lengths,
            "target_ids": [
                target_ids[row, : lengths[row]].tolist() for row in range(len(records))
            ],
            "predicted_ids": [
                predicted[row, : lengths[row]].tolist() for row in range(len(records))
            ],
            "profile_token_roles": [
                roles[row, : lengths[row]].tolist() for row in range(len(records))
            ],
            "profile_field_ids": [
                field_ids[row, : lengths[row]].tolist() for row in range(len(records))
            ],
            "token_ce_sum": ce_sums,
            "token_count": counts,
        }
    )


def _cache_manifest_sha256(dataset) -> str | None:
    """Digest the paired-cache manifest backing the held-out split."""
    from src.edit_regen.models import sha256_file

    inner = getattr(dataset, "datasets", [dataset])
    for candidate in inner:
        cache_path = getattr(candidate, "cache_path", None)
        if cache_path is None:
            continue
        manifest = Path(cache_path) / "manifest.json"
        if manifest.exists():
            return sha256_file(manifest)
    return None


__all__ = ["CONFIG_NAME", "DecodeOptions", "decode", "shard_bounds"]
