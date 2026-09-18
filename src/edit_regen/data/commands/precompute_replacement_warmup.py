"""Build the profile-pair replacement-warmup cache (10M pool x 10M pool)."""

from __future__ import annotations

import argparse
import os
import shlex
import sys

from ..profiles.pool import (
    DEFAULT_PROFILE_CACHE,
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
)
from ..profiles.synthesis import DEFAULT_ANGLOPHONE_PROFILES
from ..replacement_warmup import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT,
    DEFAULT_PRECOMPUTE_COMMAND,
    DEFAULT_SEED,
    DEFAULT_TRAIN_PAIRS,
    DEFAULT_UPSAMPLE_FACTOR,
    DEFAULT_VALIDATION_PAIRS,
    build_replacement_warmup_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pair 10M profiles: the source profile rendered as a `key: value; ` document, the "
            "target profile as the conditioning, every value a variable-length replacement. "
            "Every target is a distinct profile of the pool split; sources are drawn with "
            "replacement and redrawn while they share a value with the target."
        )
    )
    parser.add_argument(
        "--train-pairs", type=int, default=DEFAULT_TRAIN_PAIRS,
        help="At most the pool's train profiles, ~14M with the anglophone rows (default: %(default)s).",
    )
    parser.add_argument("--validation-pairs", type=int, default=DEFAULT_VALIDATION_PAIRS)
    parser.add_argument("--profile-root", default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--profile-subset", action="append", dest="subsets", choices=list(DEFAULT_SUBSETS),
        help="Repeatable pool subset; defaults to both.",
    )
    parser.add_argument(
        "--profile-cache", default=DEFAULT_PROFILE_CACHE,
        help="Paired 10M cache whose validation split the profile draws must respect; "
             "pass an empty string to skip the check.",
    )
    parser.add_argument("--profile-validation-size", type=int, default=DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--profile-split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--anglophone-profiles", type=int, default=DEFAULT_ANGLOPHONE_PROFILES,
        help="Generated en_GB/en_US/en_CA/en_AU/en_IE profiles drawn alongside the pool's "
             "10.67M rows; 0 draws none (default: %(default)s).",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Render worker processes (default: min(32, available CPUs)).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--upsample-factor", type=int, default=DEFAULT_UPSAMPLE_FACTOR,
        help="CTC frames per source token in the model's single pass; a field whose target "
             "needs more is dropped from the pair (default: %(default)s).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    workers = int(args.workers) if args.workers is not None else min(32, available)
    subsets = tuple(args.subsets) if args.subsets else DEFAULT_SUBSETS
    print(
        f"Building {args.output}\n  pairs={args.train_pairs:,} train / {args.validation_pairs:,} "
        f"validation profiles={list(subsets)} workers={workers} chunk={args.batch_size} "
        f"anglophone_profiles={args.anglophone_profiles:,} upsample_factor={args.upsample_factor}",
        flush=True,
    )
    manifest = build_replacement_warmup_cache(
        cache_path=args.output,
        train_pairs=args.train_pairs,
        validation_pairs=args.validation_pairs,
        profile_root=args.profile_root,
        subsets=subsets,
        profile_cache=args.profile_cache or None,
        validation_size=args.profile_validation_size,
        split_seed=args.profile_split_seed,
        seed=args.seed,
        anglophone_profiles=args.anglophone_profiles,
        workers=workers,
        chunk_size=args.batch_size,
        upsample_factor=args.upsample_factor,
        force=args.force,
        build_command=shlex.join([*DEFAULT_PRECOMPUTE_COMMAND.split(), *sys.argv[1:]]),
    )
    for split, statistics in manifest["statistics"].items():
        pairs = statistics.get("pairs", 0)
        print(
            f"  {split}: {pairs:,} pairs, {statistics.get('edit_spans', 0):,} edit spans "
            f"({statistics.get('fields', 0) / max(pairs, 1):.1f} fields/pair), "
            f"max {statistics.get('max_source_tokens', 0):,} source tokens"
        )
    print(f"  widest replacement needs upsample_factor {manifest['max_required_upsample_factor']} "
          f"(built at {manifest['upsample_factor']})")
    if manifest["skipped"]:
        print(f"  skipped: {manifest['skipped']}")


if __name__ == "__main__":
    main()
