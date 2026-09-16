"""Sampling and scoring for the autoregressive profile LM.

The model is a stock causal LM trained on one profile per row, framed
``[BOS] key:value; ... [EOS]``.  Sampling it is therefore ordinary temperature
sampling from a one-token prompt: every prompt is ``[BOS]``, so the batch needs
no padding at all, and a sample ends at the first EOS.

Scoring reuses :mod:`src.edit_regen.evaluation.generation` unchanged -- the
same validity flags, per-field diversity, distribution distances against a
reference cohort and keyed-hash collision index the DDIM evaluation uses.  Two
things are specific to this model:

* the corpus is rendered with a per-profile key permutation, so the headline
  validity flag is ``unordered_strict_generation_valid`` rather than
  ``strict_generation_valid``; ``ordered_keys`` becomes the diagnostic that
  says whether the model collapsed back onto schema order;
* a generation carries no token roles or field ids, so they are recovered by
  re-rendering the parse in the order the model emitted it and annotating the
  tokenizer's own offsets.  Only a sample that round trips exactly is offered
  to the collision index -- anything else would hash a value the model did not
  actually write.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig
from transformers import PreTrainedTokenizerBase

from src.edit_regen.data.contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    TEN_M_IDENTIFIER_FIELDS,
    TEN_M_PROFILE_SCHEMA,
)
from src.edit_regen.data.profiles.serialization import annotate_offsets, render_profile

from .generation import (
    CollisionIndex,
    GenerationMetrics,
    ParsedProfile,
    ReferenceCalibration,
    field_format_summary,
    parse_eos_truncated_profile,
    parse_profile_text,
)


# Values never leave this module in the clear: every counter downstream is
# keyed-HMAC hashed under this domain key.
PROFILE_LM_HASH_KEY = b"edit-regen-profile-lm-generation-v1"
FORMAT_PREFIX = "format"


def parse_generation(
    token_ids: Sequence[int],
    tokenizer: PreTrainedTokenizerBase,
    *,
    profile_keys: Sequence[str],
) -> ParsedProfile:
    """Parse one sampled continuation, truncated at its first EOS."""
    return parse_eos_truncated_profile(
        token_ids,
        eos_token_id=int(tokenizer.eos_token_id),
        pad_token_id=int(tokenizer.pad_token_id),
        decode_tokens=lambda values: tokenizer.decode(
            values, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        encode_text=lambda text: tokenizer.encode(text, add_special_tokens=False),
        profile_keys=profile_keys,
    )


def annotate_parsed_profile(
    parsed: ParsedProfile,
    tokenizer: PreTrainedTokenizerBase,
    *,
    profile_keys: Sequence[str],
) -> tuple[list[int], list[int], list[int]] | None:
    """Recover ``(token_ids, roles, field_ids)`` for a sampled profile.

    Returns ``None`` for a sample that does not round trip: its token ids are
    not the ones re-rendering would produce, so a collision query would be over
    a value the model did not write. The caller reports how many were skipped.
    """
    if not parsed.unordered_parse_valid:
        return None
    index = {key: position for position, key in enumerate(profile_keys)}
    emitted = [key for key, _ in parsed.entries]
    text, spans = render_profile(
        dict(parsed.entries), emitted, grammar=TEN_M_PROFILE_SCHEMA.grammar
    )
    if text != parsed.text:
        return None
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = [int(value) for value in encoded["input_ids"]]
    if tuple(token_ids) != tuple(parsed.payload_token_ids):
        return None
    # render_profile numbers fields by their position in the key order it was
    # given, which here is the order the model emitted them.
    canonical = [
        (start, stop, role, index[emitted[field_id]])
        for start, stop, role, field_id in spans
    ]
    roles, field_ids = annotate_offsets(
        encoded["offset_mapping"], canonical, source_index="generation"
    )
    eos = int(tokenizer.eos_token_id)
    return (
        [*token_ids, eos],
        [*roles, PROFILE_TOKEN_ROLE_OTHER],
        [*field_ids, PROFILE_NO_FIELD_ID],
    )


@torch.inference_mode()
def sample_profile_token_ids(
    model,
    tokenizer: PreTrainedTokenizerBase,
    *,
    count: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    device=None,
) -> list[list[int]]:
    """Sample ``count`` profiles from the ``[BOS]`` prompt.

    Every prompt is one token, so there is nothing to pad and no prompt width
    to strip beyond it. Decoded text never leaves the caller.
    """
    if int(count) <= 0 or int(batch_size) <= 0:
        raise ValueError("count and batch_size must be positive")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive for sampling")
    if not 0.0 < float(top_p) <= 1.0:
        raise ValueError("top_p must lie in (0, 1]")
    device = device if device is not None else next(model.parameters()).device
    bos = int(tokenizer.bos_token_id)
    eos = int(tokenizer.eos_token_id)
    pad = int(tokenizer.pad_token_id)
    # `generate` samples from the global RNG -- it takes no generator of its
    # own -- so seed it for reproducibility and restore the state afterwards,
    # or an in-loop validation would reseed the run it is validating.
    cpu_rng_state = torch.get_rng_state() if seed is not None else None
    cuda_rng_state = (
        torch.cuda.get_rng_state_all()
        if seed is not None and torch.cuda.is_available()
        else None
    )
    if seed is not None:
        torch.manual_seed(int(seed))

    was_training = model.training
    cache_flag = getattr(model.config, "use_cache", None)
    model.eval()
    model.config.use_cache = True
    samples: list[list[int]] = []
    try:
        while len(samples) < int(count):
            width = min(int(batch_size), int(count) - len(samples))
            prompt = torch.full((width, 1), bos, dtype=torch.long, device=device)
            kwargs: dict[str, Any] = {
                "input_ids": prompt,
                "attention_mask": torch.ones_like(prompt),
                "max_new_tokens": int(max_new_tokens),
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "eos_token_id": eos,
                "pad_token_id": pad,
                "use_cache": True,
            }
            # 0 means "no cut"; transformers spells that as top_k=None.
            kwargs["top_k"] = int(top_k) if int(top_k) > 0 else None
            generated = model.generate(**kwargs)
            for row in generated[:, prompt.shape[1] :].detach().cpu().tolist():
                samples.append([int(value) for value in row])
    finally:
        model.config.use_cache = cache_flag
        if was_training:
            model.train()
        if cpu_rng_state is not None:
            torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    return samples


def build_reference_cohort(
    dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    profile_keys: Sequence[str],
    count: int,
    hash_key: bytes | str = PROFILE_LM_HASH_KEY,
    near_collision_threshold: int = 16,
) -> tuple[ReferenceCalibration, CollisionIndex, list[ParsedProfile]]:
    """Calibrate against real profiles from the cache, with their own tokens.

    Every rate the generations are scored on is reported next to this cohort's
    rate under the same checker, so a field the inventory simply does not cover
    reads as a coverage ceiling rather than as a model failure.

    The cohort is taken by an even stride rather than as a prefix: the pool's
    two subsets are separate tasks concatenated back to back, and they differ
    in what they state (Mockaroo is sparse on postcode and state) and in how
    they state it, so a prefix short of the first subset's length would
    calibrate against one subset and call the other's marginals a drift.
    """
    reference = ReferenceCalibration(hash_key=hash_key, profile_keys=profile_keys)
    collisions = CollisionIndex(
        hash_key=hash_key,
        profile_keys=profile_keys,
        near_collision_threshold=int(near_collision_threshold),
    )
    parsed_rows: list[ParsedProfile] = []
    eos = int(tokenizer.eos_token_id)
    total = len(dataset)
    wanted = min(int(count), total)
    stride = max(1, total // wanted) if wanted else 1
    for index in list(range(0, total, stride))[:wanted]:
        row = dataset[index]
        ids = list(row["input_ids"])
        roles = list(row["profile_token_roles"])
        field_ids = list(row["profile_field_ids"])
        # The cached row is framed [BOS] ... [EOS]; a generation is not, so
        # drop the prompt token before both the parse and the index.
        payload, payload_roles, payload_fields = ids[1:], roles[1:], field_ids[1:]
        text = tokenizer.decode(
            payload[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        parsed = parse_profile_text(
            text,
            profile_keys=profile_keys,
            payload_token_ids=payload[:-1],
            truncated_token_ids=payload,
            eos_present=True,
            eos_terminal=True,
        )
        reference.update(parsed)
        collisions.add_reference(
            payload, payload_roles, payload_fields, eos_token_id=eos
        )
        parsed_rows.append(parsed)
    return reference, collisions, parsed_rows


def score_generations(
    samples: Sequence[Sequence[int]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    profile_keys: Sequence[str],
    reference: ReferenceCalibration,
    collisions: CollisionIndex | None = None,
    reference_profiles: Sequence[ParsedProfile] = (),
    scorer=None,
    hash_key: bytes | str = PROFILE_LM_HASH_KEY,
    near_collision_threshold: int = 16,
    include_state: bool = False,
) -> dict[str, Any]:
    """Aggregate one cohort of samples into the generation metrics document.

    ``include_state`` adds the mergeable counter state, which a sharded run
    needs and an in-loop validation does not -- it is one entry per distinct
    generation, so it would dominate ``validation.jsonl``.
    """
    metrics = GenerationMetrics(
        hash_key=hash_key,
        profile_keys=profile_keys,
        reference=reference,
        near_collision_threshold=int(near_collision_threshold),
    )
    parsed_samples: list[ParsedProfile] = []
    collision_evaluated = 0
    for token_ids in samples:
        parsed = parse_generation(token_ids, tokenizer, profile_keys=profile_keys)
        parsed_samples.append(parsed)
        collision = None
        if collisions is not None:
            annotated = annotate_parsed_profile(
                parsed, tokenizer, profile_keys=profile_keys
            )
            if annotated is not None:
                collision = collisions.query(
                    *annotated, eos_token_id=int(tokenizer.eos_token_id)
                )
                collision_evaluated += 1
        metrics.update(parsed, collision=collision)

    fields = [field for field in TEN_M_IDENTIFIER_FIELDS if field in set(profile_keys)]
    format_metrics, _ = field_format_summary(
        parsed_samples, fields, scorer, prefix=FORMAT_PREFIX
    )
    reference_format: dict[str, float] = {}
    if reference_profiles:
        reference_format, _ = field_format_summary(
            list(reference_profiles), fields, scorer, prefix=FORMAT_PREFIX
        )
    return {
        "generation": metrics.finalize(),
        "generation_state": metrics.to_state() if include_state else None,
        "format": format_metrics,
        "format_reference": reference_format,
        "sample_count": len(parsed_samples),
        "collision_evaluated": collision_evaluated,
        "collision_reference_profiles": (
            0 if collisions is None else collisions.reference_profiles
        ),
    }


def load_format_scorer(paths: Sequence[str] | None):
    """The mined-template scorer, or ``None`` when no inventory is configured."""
    if not paths:
        return None
    from .profile_reconstruction.formats import InventoryScorer

    return InventoryScorer.load(*paths, required_fields=TEN_M_IDENTIFIER_FIELDS)


def resolve_generation_keys(dataset) -> tuple[str, ...]:
    """The field vocabulary the configured caches were built with."""
    from src.edit_regen.data.contracts import resolve_profile_keys

    return tuple(resolve_profile_keys(dataset))


def evaluate_configured_profile_lm(
    *,
    config: Mapping[str, Any] | DictConfig,
    target_ckpt_path: str | None = None,
    seed: int = 42,
    num_samples: int = 50000,
    batch_size: int = 256,
    reference_profiles: int = 100000,
    max_new_tokens: int = 384,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    shard_index: int = 0,
    shard_count: int = 1,
    format_inventories: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Sample a trained profile LM and score the cohort.

    ``shard_index``/``shard_count`` split the cohort across independent
    single-GPU jobs. Each shard seeds its sampler from ``seed + shard_index``
    and calibrates against the *whole* reference cohort, which is CPU-only, so
    its reference-relative metrics and its calibration identity match the
    unsharded run and the shards merge with ``GenerationMetrics.merge_states``.
    """
    from src.edit_regen import models
    from src.edit_regen.config import args_from_config
    from src.edit_regen.data import DataMode, build_data_bundle
    from src.edit_regen.models.checkpoints import resolve_model_checkpoint, sha256_file
    from src.edit_regen.runtime import model_device, set_seed

    started = time.perf_counter()
    model_args, data_args, training_args = args_from_config(config)
    if not str(model_args.llm_name).startswith("profile_lm_"):
        raise ValueError(
            "Profile-LM evaluation requires a profile_lm_* architecture; got "
            f"{model_args.llm_name!r}"
        )
    if target_ckpt_path is not None:
        model_args.pretrained_ckpt_path = str(target_ckpt_path)
    if not model_args.pretrained_ckpt_path:
        raise ValueError("Profile-LM evaluation requires a trained checkpoint")
    checkpoint = resolve_model_checkpoint(model_args.pretrained_ckpt_path)
    if int(num_samples) <= 0 or int(batch_size) <= 0:
        raise ValueError("num_samples and batch_size must be positive")
    if int(shard_count) < 1 or not 0 <= int(shard_index) < int(shard_count):
        raise ValueError("shard_index must lie inside [0, shard_count)")

    # The reference cohort is the held-out split, read through the same cache
    # the run trained on.
    data_args.tasks = data_args.eval_tasks
    data_args.num_samples = None
    data_args.is_test = True
    set_seed(int(seed))
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    device = model_device()
    model = model.to(device).eval()
    dataset = build_data_bundle(
        data_args, tokenizer, mode=DataMode.TEXT
    ).dataset
    profile_keys = resolve_generation_keys(dataset)
    reference, collisions, reference_parsed = build_reference_cohort(
        dataset, tokenizer, profile_keys=profile_keys, count=int(reference_profiles)
    )

    # Contiguous slices, so the shards together are exactly the cohort.
    total = int(num_samples)
    per_shard, remainder = divmod(total, int(shard_count))
    count = per_shard + (1 if int(shard_index) < remainder else 0)
    samples = sample_profile_token_ids(
        model,
        tokenizer,
        count=count,
        batch_size=int(batch_size),
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        seed=int(seed) + int(shard_index),
        device=device,
    )
    result = score_generations(
        samples,
        tokenizer,
        profile_keys=profile_keys,
        reference=reference,
        collisions=collisions,
        reference_profiles=reference_parsed,
        scorer=load_format_scorer(format_inventories),
        # Only a sharded run needs to merge; an unsharded one is already whole.
        include_state=int(shard_count) > 1,
    )
    result.update(
        {
            "evaluator": "profile_lm",
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "objective": _checkpoint_objective(checkpoint),
            "profile_keys": list(profile_keys),
            "reference_state": reference.to_state() if int(shard_count) > 1 else None,
            "sampling": {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_new_tokens": int(max_new_tokens),
                "seed": int(seed) + int(shard_index),
            },
            "protocol": {
                "requested_samples": total,
                "shard_index": int(shard_index),
                "shard_count": int(shard_count),
                "reference_profiles": int(reference.profiles),
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    return result


def _checkpoint_objective(checkpoint: Path) -> dict[str, Any] | None:
    """The run's `profile_lm_objective.json`, when the trainer wrote one.

    It records the schema, grammar and key-order policy the checkpoint was
    trained under, so a reader can tell a shuffled-key model from a
    schema-order one rather than inferring it from the numbers.
    """
    import json

    for candidate in (
        Path(checkpoint).parent / "profile_lm_objective.json",
        Path(checkpoint).parent.parent / "profile_lm_objective.json",
    ):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


__all__ = [
    "FORMAT_PREFIX",
    "evaluate_configured_profile_lm",
    "PROFILE_LM_HASH_KEY",
    "annotate_parsed_profile",
    "build_reference_cohort",
    "load_format_scorer",
    "parse_generation",
    "resolve_generation_keys",
    "sample_profile_token_ids",
    "score_generations",
]
