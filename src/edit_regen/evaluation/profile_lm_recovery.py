"""Score a run-on profile-LM cohort by cutting each sample at its first profile.

The first profile LM was trained with SmolLM's `<|endoftext|>` serving as BOS,
EOS *and* pad, so `DataCollatorForLanguageModeling` -- which masks labels by
value -- turned every real EOS label into `-100` and the model was never
supervised to stop.  Its samples are therefore run-ons: a coherent profile,
then another one, then decay, all the way to the token cap.  The fix lives in
`data/profiles/lm.py` (pad with `<|im_end|>`), but the cohort already sampled
from the broken checkpoint is still worth reading -- what it cannot tell us is
whether the model stops, and what it can tell us is whether the profile it
writes *before* running on is well formed and diverse.

This module recovers that first profile and hands it to the ordinary scorer.
Nothing here re-implements a metric: the recovered profile is re-encoded and
passed to :func:`~.profile_lm.score_generations`, so every format rate,
uniqueness rate, entropy and collision number is produced by the same code, and
calibrated against the same held-out cohort, as a normal evaluation.

**The boundary rule is the first repeated schema key.**  A profile states each
field at most once, so the second time a key appears the model has moved on to
a new record.  The rule is deliberately literal: a segment that is not a
`key:value` pair at all, or whose key is not in the schema, does not end the
profile -- it stays in and is scored as the malformed field it is.  Cutting on
junk instead would quietly delete the model's mistakes and inflate every rate.

A sample whose key never repeats ran to the token cap mid-value, so its
trailing segment is dropped as incomplete.  Both outcomes are counted in the
returned `recovery` block; read it before reading the rates, because it says
how much of each sample survived the cut.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.ipc as ipc
import torch
from transformers import PreTrainedTokenizerBase

from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA


RECOVERY_BOUNDARY_REPEATED_KEY = "repeated_key"
RECOVERY_BOUNDARY_TOKEN_CAP = "token_cap"


def split_first_profile(
    text: str,
    *,
    profile_keys: Sequence[str],
    grammar=TEN_M_PROFILE_SCHEMA.grammar,
) -> tuple[str, dict[str, Any]]:
    """Cut one run-on generation where its second profile begins.

    Returns the recovered text and a diagnostic record. The cut is made at the
    first segment whose key has already been stated; when no key repeats the
    sample ran to the token cap and its final segment -- truncated mid-value --
    is dropped instead.
    """
    allowed = set(profile_keys)
    segments = text.split(grammar.field)
    seen: set[str] = set()
    kept: list[str] = []
    malformed = 0
    boundary = RECOVERY_BOUNDARY_TOKEN_CAP
    for segment in segments:
        key, separator, _ = segment.partition(grammar.pair)
        if separator and key in allowed:
            if key in seen:
                boundary = RECOVERY_BOUNDARY_REPEATED_KEY
                break
            seen.add(key)
        else:
            # Not a schema field: junk the model emitted mid-profile. It is
            # kept so the scorer sees it, but counted so the cut is auditable.
            malformed += 1
        kept.append(segment)
    else:
        # No key repeated, so nothing marked the end: the generation was still
        # writing its first profile when the cap hit, and the last segment is a
        # half-written value.
        if kept:
            last = kept.pop()
            key, separator, _ = last.partition(grammar.pair)
            if not (separator and key in allowed):
                malformed -= 1
    return grammar.field.join(kept), {
        "boundary": boundary,
        "kept_fields": len(kept),
        "malformed_segments": malformed,
        "total_segments": len(segments),
    }


def read_generation_texts(paths: Sequence[str | Path]) -> list[str]:
    """Every generation's text, in evaluation-index order across the shards."""
    rows: list[tuple[int, str]] = []
    for path in paths:
        table = ipc.open_file(str(path)).read_all()
        indices = table.column("evaluation_index").to_pylist()
        texts = table.column("text").to_pylist()
        rows.extend(zip(indices, texts))
    rows.sort(key=lambda row: row[0])
    return [text for _, text in rows]


def recover_cohort(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    profile_keys: Sequence[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Cut every generation and re-encode it as a sample that terminates.

    The recovered token ids end in EOS, which is exactly what a correctly
    trained model would have emitted, so the ordinary parser sees a terminated
    profile rather than a truncation.
    """
    eos = int(tokenizer.eos_token_id)
    samples: list[list[int]] = []
    boundaries = {
        RECOVERY_BOUNDARY_REPEATED_KEY: 0,
        RECOVERY_BOUNDARY_TOKEN_CAP: 0,
    }
    kept_fields = 0
    malformed_total = 0
    samples_with_malformed = 0
    for text in texts:
        recovered, record = split_first_profile(text, profile_keys=profile_keys)
        boundaries[record["boundary"]] += 1
        kept_fields += record["kept_fields"]
        malformed_total += record["malformed_segments"]
        samples_with_malformed += 1 if record["malformed_segments"] else 0
        samples.append(
            [*tokenizer.encode(recovered, add_special_tokens=False), eos]
        )
    count = max(len(texts), 1)
    return samples, {
        "samples": len(texts),
        "boundary_repeated_key": boundaries[RECOVERY_BOUNDARY_REPEATED_KEY],
        "boundary_repeated_key_rate": (
            boundaries[RECOVERY_BOUNDARY_REPEATED_KEY] / count
        ),
        "boundary_token_cap": boundaries[RECOVERY_BOUNDARY_TOKEN_CAP],
        "mean_kept_fields": kept_fields / count,
        "malformed_segments": malformed_total,
        "samples_with_malformed_segment": samples_with_malformed,
        "samples_with_malformed_segment_rate": samples_with_malformed / count,
    }


def analyze_generated_shards(
    shard_paths: Sequence[str | Path],
    *,
    overrides: Sequence[str],
    reference_profiles: int,
    config_name: str = "evaluate",
) -> dict[str, Any]:
    """Recover first profiles from a sampled cohort and score them."""
    from src.edit_regen.config import args_from_config
    from src.edit_regen.config._argument_parsing import compose_config
    from src.edit_regen.data import DataMode, build_data_bundle
    from src.edit_regen.data.profiles.lm import load_profile_lm_tokenizer

    from .profile_lm import (
        build_reference_cohort,
        load_format_scorer,
        resolve_generation_keys,
        score_generations,
    )

    config = compose_config(config_name=config_name, overrides=list(overrides))
    # Same reason as the sampler: this never trains, but it builds the run's
    # `TextTrainingArguments`, and Hugging Face refuses bf16 there unless the
    # setup declares CPU.
    cpu_overrides = {"use_cpu": True} if not torch.cuda.is_available() else {}
    _, data_args, _ = args_from_config(config, **cpu_overrides)
    data_args.tasks = data_args.eval_tasks
    data_args.num_samples = None
    data_args.is_test = True
    # The cache's own tokenizer: the same pinned SmolLM revision the rows
    # were built with, padding with `<|im_end|>` so pad and EOS stay
    # distinct. No model is loaded -- this scores text, it does not sample.
    tokenizer = load_profile_lm_tokenizer()
    dataset = build_data_bundle(data_args, tokenizer, mode=DataMode.TEXT).dataset
    profile_keys = resolve_generation_keys(dataset)

    texts = read_generation_texts(shard_paths)
    samples, recovery = recover_cohort(
        texts, tokenizer, profile_keys=profile_keys
    )
    reference, collisions, reference_parsed = build_reference_cohort(
        dataset, tokenizer, profile_keys=profile_keys, count=int(reference_profiles)
    )
    inventories = (
        config.get("evaluation", {}).get("profile_lm", {}).get("format_inventories")
    )
    result = score_generations(
        samples,
        tokenizer,
        profile_keys=profile_keys,
        reference=reference,
        collisions=collisions,
        reference_profiles=reference_parsed,
        scorer=load_format_scorer(inventories),
    )
    result["evaluator"] = "profile_lm_recovery"
    result["recovery"] = recovery
    result["shards"] = [str(Path(path).resolve()) for path in shard_paths]
    result["profile_keys"] = list(profile_keys)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Cut run-on profile-LM generations at their first profile and "
            "score format validity and diversity against the held-out cohort."
        )
    )
    parser.add_argument(
        "--shards",
        required=True,
        help="glob over the generated_profiles.shard-*.arrow files",
    )
    parser.add_argument(
        "--output", required=True, help="where to write the metrics document"
    )
    parser.add_argument("--reference-profiles", type=int, default=20000)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="a Hydra override, repeatable (e.g. preset=profile_lm/smollm_135m)",
    )
    arguments = parser.parse_args(argv)

    paths = sorted(glob.glob(arguments.shards))
    if not paths:
        parser.error(f"no shards matched {arguments.shards!r}")
    result = analyze_generated_shards(
        paths,
        overrides=arguments.override,
        reference_profiles=arguments.reference_profiles,
    )
    destination = Path(arguments.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "analyze_generated_shards",
    "read_generation_texts",
    "recover_cohort",
    "split_first_profile",
]
