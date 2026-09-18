"""Build the paired ModernBERT/Qwen cache over the 10.67M profile pool."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..profiles.pool import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    build_pooled_profile_cache,
    verify_pool_sources,
)


# `full_address_v1` is the pruning being gone: a `profiles` row states the whole
# `street, number, postcode, city, country` its source gave it, and a consumer
# that wants a part cuts it out itself. That changed
# `ROW_NORMALIZERS["profiles"]`, so every cache built before it is refused.
DEFAULT_OUTPUT = (
    "data/10M_profiles/cache/"
    "10M_profiles_full_address_v1_modernbert_enc_qwen3_0.6B_dec_profile_reconstruction"
)


def _verify(cache_path: str, subsets: tuple[str, ...]) -> int:
    """Report source drift for each subset cache; return a process exit code."""
    drifted = False
    for subset in subsets:
        problems = verify_pool_sources(Path(cache_path) / subset)
        if not problems:
            print(f"  {subset}: sources match")
            continue
        drifted = True
        print(f"  {subset}: {len(problems)} problem(s)")
        for problem in problems:
            print(f"    - {problem}")
    if drifted:
        print(
            "\nThe cache no longer matches its source. Rebuild only after "
            "checking what changed: a source that dropped a serialized field "
            "would rebuild that field as permanently empty."
        )
    return 1 if drifted else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render, tokenize, and cache the scronion profile pool for "
            "profile-reconstruction training."
        )
    )
    parser.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--subset",
        action="append",
        dest="subsets",
        choices=list(DEFAULT_SUBSETS),
        help="Repeatable; defaults to every subset.",
    )
    parser.add_argument(
        "--validation-size",
        type=int,
        default=DEFAULT_VALIDATION_SIZE,
        help="Profiles held out per subset (default: %(default)s).",
    )
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Tokenizer worker processes (default: min(32, available CPUs)).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--max-records-per-subset",
        type=int,
        default=None,
        help="Cap rows per subset; for smoke builds.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help=(
            "Audit an existing cache against the source parquet it was built "
            "from -- content hashes plus the columns the source still exports "
            "-- and exit non-zero on any drift. Builds nothing."
        ),
    )
    args = parser.parse_args()

    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    workers = int(args.workers) if args.workers is not None else min(32, available)
    subsets = tuple(args.subsets) if args.subsets else DEFAULT_SUBSETS

    if args.verify_only:
        raise SystemExit(_verify(args.output, subsets))

    print(
        f"Building {args.output} from {args.source_root}\n"
        f"  subsets={list(subsets)} workers={workers} "
        f"chunk={args.batch_size} validation_size={args.validation_size}",
        flush=True,
    )
    manifest = build_pooled_profile_cache(
        cache_path=args.output,
        source_root=args.source_root,
        subsets=subsets,
        validation_size=args.validation_size,
        split_seed=args.split_seed,
        workers=workers,
        chunk_size=args.batch_size,
        max_records_per_subset=args.max_records_per_subset,
        force=args.force,
    )
    for subset, entry in manifest["subsets"].items():
        splits = entry["splits"]
        print(
            f"  {subset}: {splits['train']['record_count']:,} train / "
            f"{splits['validation']['record_count']:,} validation"
        )


if __name__ == "__main__":
    main()
