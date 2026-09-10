"""Held-out representation and decoded-generation evaluation for profile DDIM."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.edit_regen.data import DataMode, build_data_bundle
from src.edit_regen.data.contracts import PROFILE_KEYS, resolve_profile_keys
from src.edit_regen.evaluation.artifact_io import ShardWriter
from src.edit_regen.evaluation.generation import (
    GenerationMetrics,
    ReferenceCalibration,
    parse_eos_truncated_profile,
)
from src.edit_regen.evaluation.variational import deterministic_standard_normal
from src.edit_regen.models.checkpoints import resolve_model_checkpoint, sha256_file


_HASH_KEY = b"edit-regen-profile-ddim-evaluation-v1"

# One row per decoded generation, for the runs that want the corpus and not
# only the aggregate. `keys`/`values` are the parse as it came out, so a row
# that failed to parse still lands here with whatever was recovered.
GENERATED_PROFILE_SCHEMA = pa.schema(
    [
        pa.field("evaluation_index", pa.int32()),
        pa.field("source_index", pa.int32()),
        pa.field("requested_fields", pa.list_(pa.string())),
        pa.field("keys", pa.list_(pa.string())),
        pa.field("values", pa.list_(pa.string())),
        pa.field("text", pa.string()),
        pa.field("parse_valid", pa.bool_()),
        pa.field("schema_valid", pa.bool_()),
        pa.field("exact_ordered_layout_match", pa.bool_()),
    ]
)
_SAMPLE_FLUSH_ROWS = 2048


def shard_suffix(shard_index: int, shard_count: int) -> str:
    """Name one shard's artifacts; an unsharded run keeps its plain names."""
    if int(shard_count) <= 1:
        return ""
    return f".shard-{int(shard_index):02d}of{int(shard_count):02d}"


def shard_path(path: Path, shard_index: int, shard_count: int) -> Path:
    suffix = shard_suffix(shard_index, shard_count)
    return path if not suffix else path.with_name(
        f"{path.stem}{suffix}{path.suffix}"
    )


class _GeneratedProfileSink:
    """Stream decoded generations into one Arrow IPC shard.

    The shard is staged as `*.partial` and promoted only by :meth:`close`, so a
    job killed mid-cohort leaves nothing a reader would mistake for a complete
    corpus.
    """

    def __init__(self, path: Path, *, flush_rows: int = _SAMPLE_FLUSH_ROWS) -> None:
        self._writer = ShardWriter(Path(path), GENERATED_PROFILE_SCHEMA)
        self._flush_rows = int(flush_rows)
        self._buffer: dict[str, list[Any]] = {
            name: [] for name in GENERATED_PROFILE_SCHEMA.names
        }

    def add(self, row: Mapping[str, Any]) -> None:
        for name, column in self._buffer.items():
            column.append(row[name])
        if len(self._buffer["text"]) >= self._flush_rows:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer["text"]:
            return
        self._writer.write(self._buffer)
        for column in self._buffer.values():
            column.clear()

    def close(self) -> int:
        self._flush()
        self._writer.close()
        return self._writer.rows


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def _parse_tokens(
    tokenizer, token_ids: Sequence[int], *, profile_keys: Sequence[str] = PROFILE_KEYS
):
    return parse_eos_truncated_profile(
        token_ids,
        eos_token_id=int(tokenizer.eos_token_id),
        pad_token_id=int(tokenizer.pad_token_id),
        decode_tokens=lambda values: tokenizer.decode(
            values,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
        encode_text=lambda text: tokenizer.encode(text, add_special_tokens=False),
        profile_keys=profile_keys,
    )


def _tensor_sha256(tensor: Tensor) -> str:
    values = tensor.detach().cpu().contiguous().float()
    digest = hashlib.sha256()
    digest.update(str(tuple(values.shape)).encode("ascii"))
    digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def _representation_metrics(
    reference: Tensor,
    generated: Tensor,
    *,
    seed: int,
    projections: int = 128,
) -> dict[str, float | int | str]:
    if reference.shape != generated.shape or reference.ndim not in {2, 3}:
        raise ValueError(
            "Reference and generated representations must match [N,D] or [N,K,D]"
        )
    latent_shape = tuple(reference.shape[1:])
    reference = reference.float().flatten(start_dim=1)
    generated = generated.float().flatten(start_dim=1)
    finite = torch.isfinite(generated).all(dim=1)
    if not finite.all():
        raise ValueError("DDIM generated non-finite representations")
    reference_mean = reference.mean(dim=0)
    generated_mean = generated.mean(dim=0)
    reference_std = reference.std(dim=0, unbiased=False)
    generated_std = generated.std(dim=0, unbiased=False)
    normalized_mean_drift = (
        ((generated_mean - reference_mean) / reference_std.clamp_min(1.0e-6))
        .square()
        .mean()
        .sqrt()
    )
    diagonal_std_error = (
        (generated_std - reference_std).norm()
        / reference_std.norm().clamp_min(1.0e-8)
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 1)
    directions = torch.randn(
        int(projections), reference.shape[1], generator=generator
    )
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-8)
    directions = directions.to(reference.device)
    sliced_wasserstein = (
        (reference @ directions.T).sort(dim=0).values
        - (generated @ directions.T).sort(dim=0).values
    ).abs().mean()
    return {
        "samples": int(reference.shape[0]),
        "dimensions": int(reference.shape[1]),
        "latent_shape": list(latent_shape),
        "finite_sample_rate": float(finite.float().mean()),
        "reference_coordinate_mean": float(reference_mean.mean()),
        "reference_coordinate_std": float(reference_std.mean()),
        "generated_coordinate_mean": float(generated_mean.mean()),
        "generated_coordinate_std": float(generated_std.mean()),
        "normalized_mean_drift": float(normalized_mean_drift),
        "diagonal_std_error": float(diagonal_std_error),
        "sliced_wasserstein_128": float(sliced_wasserstein),
        "reference_sha256": _tensor_sha256(reference),
        "generated_sha256": _tensor_sha256(generated),
    }


@torch.no_grad()
def evaluate_configured_profile_ddim(
    *,
    config: Mapping[str, Any] | DictConfig,
    target_ckpt_path: str | None = None,
    seed: int = 42,
    batch_size: int = 16,
    dataloader_num_workers: int = 1,
    num_samples: int | None = None,
    sampling_steps: int | None = None,
    example_count: int = 6,
    samples_path: str | Path | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Generate DDIM latents for held-out layouts, decode, and audit them.

    ``samples_path`` persists every decoded generation to one Arrow IPC shard
    (:data:`GENERATED_PROFILE_SCHEMA`) instead of keeping only the
    ``example_count`` examples the metrics document carries. With
    ``num_samples`` left at ``None`` the cohort is one generation per held-out
    layout, so the shard is the generated counterpart of the held-out split.

    ``shard_index``/``shard_count`` generate one contiguous slice of that
    cohort, so N single-GPU jobs cover it in 1/N of the wall clock and every
    artifact carries a ``.shard-IIofNN`` name. Sampling noise is keyed by the
    row's stable ``source_index``, so a slice generates exactly the profiles
    the unsharded run would have generated for those rows. Each shard still
    calibrates against the *whole* reference cohort, which is CPU-only, so its
    reference-relative metrics — and the shared calibration identity the
    metric merge checks — match the unsharded run.
    """
    from src.edit_regen import models
    from src.edit_regen.config import (
        args_from_config,
        experiment_name,
        profile_ddim_config_from_config,
    )
    from src.edit_regen.models.vae_profile_ddim import load_vae_monitor_decoder
    from src.edit_regen.runtime import model_device, set_seed

    started = time.perf_counter()
    model_args, data_args, training_args = args_from_config(config)
    if str(model_args.llm_name) != "vae_profile_ddim":
        raise ValueError("Profile-DDIM evaluation requires llm_name='vae_profile_ddim'")
    if target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = str(target_ckpt_path)
    if not model_args.pretrained_ckpt_path:
        raise ValueError("Profile-DDIM evaluation requires a trained checkpoint")
    checkpoint = resolve_model_checkpoint(model_args.pretrained_ckpt_path)
    if num_samples is not None and int(num_samples) <= 0:
        raise ValueError("num_samples must be positive")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if int(shard_count) < 1 or not 0 <= int(shard_index) < int(shard_count):
        raise ValueError("shard_index must lie inside [0, shard_count)")

    # Evaluation always consumes the configured held-out profile-pair task.
    data_args.tasks = data_args.eval_tasks
    data_args.num_samples = int(num_samples) if num_samples is not None else None
    set_seed(int(seed))
    model, encoder_tokenizer = models.load_model_and_tokenizer(
        model_args,
        training_args,
        profile_ddim_config=profile_ddim_config_from_config(config),
    )
    device = model_device()
    model = model.to(device).eval()
    bundle = build_data_bundle(
        data_args,
        encoder_tokenizer,
        mode=DataMode.VAE_PROFILE_DDIM,
        encoder_tokenizer=encoder_tokenizer,
    )
    records = bundle.dataset
    if not len(records):
        raise ValueError("Profile-DDIM evaluation dataset is empty")
    profile_keys = resolve_profile_keys(records)
    if int(model.ddim_config.layout_fields) != len(profile_keys):
        raise ValueError(
            f"model.ddim.layout_fields={model.ddim_config.layout_fields} does not "
            f"match the {len(profile_keys)}-field vocabulary of the evaluation dataset"
        )
    base, remainder = divmod(len(records), int(shard_count))
    start = int(shard_index) * base + min(int(shard_index), remainder)
    stop = start + base + int(int(shard_index) < remainder)
    if start == stop:
        raise ValueError(
            f"shard {shard_index} of {shard_count} is empty: the cohort holds "
            f"{len(records)} rows"
        )
    cohort = Subset(records, range(start, stop))
    loader = DataLoader(
        cohort,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(dataloader_num_workers),
        collate_fn=bundle.collator,
        persistent_workers=bool(dataloader_num_workers),
    )
    decoder, qwen_tokenizer = load_vae_monitor_decoder(
        model.source_vae_path,
        device=device,
        cache_dir=training_args.cache_dir,
    )
    load_seconds = time.perf_counter() - started

    reference_calibration = ReferenceCalibration(
        hash_key=_HASH_KEY, profile_keys=profile_keys
    )
    # Calibrate against the exact target cohort before evaluating generations.
    calibration_started = time.perf_counter()
    for index in range(len(records)):
        record = records[index]
        parsed = _parse_tokens(
            qwen_tokenizer, record["input_ids"], profile_keys=profile_keys
        )
        if not parsed.parse_valid:
            raise RuntimeError(f"Held-out reference row {index} is not canonical")
        reference_calibration.update(parsed)
    calibration_seconds = time.perf_counter() - calibration_started
    generation = GenerationMetrics(
        hash_key=_HASH_KEY, reference=reference_calibration, profile_keys=profile_keys
    )

    sink = (
        _GeneratedProfileSink(
            shard_path(Path(samples_path), shard_index, shard_count)
        )
        if samples_path
        else None
    )
    reference_latents: list[Tensor] = []
    generated_latents: list[Tensor] = []
    examples: list[dict[str, Any]] = []
    exact_layout = field_set_match = 0
    sample_seconds = decode_seconds = 0.0
    offset = start
    iterator = tqdm(loader, desc="DDIM held-out generation", disable=not show_progress)
    for raw_batch in iterator:
        batch = _to_device(raw_batch, device)
        batch_count = int(batch["qwen_total_lengths"].shape[0])
        rows = batch["source_indices"].detach().cpu()
        initial_noise = deterministic_standard_normal(
            rows,
            0,
            model.ddim_config.latent_slots * model.ddim_config.latent_dim,
            base_seed=int(seed),
            stream="profile-ddim-evaluation",
            device=device,
        ).reshape(
            batch_count,
            model.ddim_config.latent_slots,
            model.ddim_config.latent_dim,
        )
        sample_started = time.perf_counter()
        reference = model.encode_target(
            batch["encoder_input_ids"], batch["encoder_attention_mask"]
        )
        sampled = model.sample(
            batch["layout_value_token_counts"],
            batch["qwen_total_lengths"],
            initial_noise=initial_noise,
            sampling_steps=sampling_steps,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sample_seconds += time.perf_counter() - sample_started
        decode_started = time.perf_counter()
        decoded = decoder.decode_prior(sampled, batch["qwen_total_lengths"])
        predicted = decoded.target_logits.argmax(dim=-1).cpu()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_seconds += time.perf_counter() - decode_started
        reference_latents.append(reference.cpu())
        generated_latents.append(sampled.cpu())

        layouts = batch["layout_value_token_counts"].cpu()
        lengths = batch["qwen_total_lengths"].cpu()
        for row in range(batch_count):
            length = int(lengths[row])
            parsed = _parse_tokens(
                qwen_tokenizer,
                predicted[row, :length].tolist(),
                profile_keys=profile_keys,
            )
            generation.update(parsed)
            requested = tuple(
                profile_keys[field_id]
                for field_id, count in enumerate(layouts[row].tolist())
                if int(count) > 0
            )
            present = tuple(key for key, _ in parsed.entries)
            exact_layout += int(present == requested)
            field_set_match += int(set(present) == set(requested))
            if sink is not None:
                sink.add(
                    {
                        "evaluation_index": offset + row,
                        "source_index": int(rows[row]),
                        "requested_fields": list(requested),
                        "keys": [key for key, _ in parsed.entries],
                        "values": [value for _, value in parsed.entries],
                        "text": parsed.text,
                        "parse_valid": bool(parsed.parse_valid),
                        "schema_valid": bool(parsed.schema_valid),
                        "exact_ordered_layout_match": bool(present == requested),
                    }
                )
            if len(examples) < int(example_count):
                examples.append(
                    {
                        "evaluation_index": offset + row,
                        "source_index": int(rows[row]),
                        "requested_fields": list(requested),
                        "qwen_total_length": length,
                        "text": parsed.text,
                        **parsed.flags(),
                    }
                )
        offset += batch_count

    written_rows = sink.close() if sink is not None else None
    reference_tensor = torch.cat(reference_latents).to(device)
    generated_tensor = torch.cat(generated_latents).to(device)
    representation = _representation_metrics(
        reference_tensor, generated_tensor, seed=int(seed)
    )
    count = stop - start
    result = {
        "evaluator": "vae_profile_ddim",
        "experiment_name": experiment_name(config),
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "source_vae_path": model.source_vae_path,
        "source_vae_sha256": model.source_vae_sha256,
        "source_component_hashes": dict(model.source_component_hashes),
        "protocol": {
            "profile_keys": list(profile_keys),
            "seed": int(seed),
            "samples": count,
            "cohort": len(records),
            "shard_index": int(shard_index),
            "shard_count": int(shard_count),
            "shard_start": start,
            "shard_stop": stop,
            "batch_size": int(batch_size),
            "sampling_steps": int(
                sampling_steps or model.ddim_config.ddim_sampling_steps
            ),
            "diffusion_steps": int(model.ddim_config.diffusion_steps),
            "eta": float(model.ddim_config.ddim_eta),
            "noise": "row-keyed standard normal by stable source_index",
            "conditioning": "held-out value-token counts and Qwen total length",
            "decoder": "frozen source-VAE projector/canvas/Qwen-LoRA argmax",
        },
        "representations": representation,
        "generation": generation.finalize(),
        "conditioning_adherence": {
            "profiles": count,
            "field_set_match_count": field_set_match,
            "field_set_match_rate": field_set_match / count,
            "exact_ordered_layout_match_count": exact_layout,
            "exact_ordered_layout_match_rate": exact_layout / count,
        },
        "examples": examples,
        "runtime": {
            "model_data_decoder_load_seconds": load_seconds,
            "reference_calibration_seconds": calibration_seconds,
            "sampling_and_encoding_seconds": sample_seconds,
            "decoding_seconds": decode_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }
    if sink is not None:
        result["generated_profiles"] = {
            "path": str(
                shard_path(Path(samples_path), shard_index, shard_count).resolve()
            ),
            "rows": written_rows,
            "columns": list(GENERATED_PROFILE_SCHEMA.names),
        }
    return result
