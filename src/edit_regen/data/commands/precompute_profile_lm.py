"""Build the SmolLM cache over the 10.67M profile pool for autoregressive training."""

from __future__ import annotations

import argparse
import os
import shlex
import sys

from ..profiles.lm import (
    BUILD_COMMAND,
    DEFAULT_KEY_ORDER_SEED,
    KEY_ORDERS,
    KEY_ORDER_SHUFFLED,
    build_profile_lm_cache,
)
from ..profiles.pool import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    verify_pool_sources,
)


DEFAULT_OUTPUT = "data/profile_lm/10M_profiles_smollm_135m_v1"
ENTRYPOINT = BUILD_COMMAND


def _verify(cache_path: str, subsets: tuple[str, ...]) -> int:
    """Report source drift for each subset cache; return a process exit code."""
    from pathlib import Path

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
            "Render, permute, tokenize and cache the scronion profile pool as "
            "plain autoregressive SmolLM rows."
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
        "--key-order",
        choices=list(KEY_ORDERS),
        default=KEY_ORDER_SHUFFLED,
        help=(
            "`shuffled` draws one permutation of the schema's fields per "
            "profile; `schema` renders every profile in schema order, which is "
            "the ablation of the shuffle (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--key-order-seed",
        type=int,
        default=DEFAULT_KEY_ORDER_SEED,
        help="Seeds the per-profile order stream (default: %(default)s).",
    )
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
        f"chunk={args.batch_size} validation_size={args.validation_size} "
        f"key_order={args.key_order} key_order_seed={args.key_order_seed}",
        flush=True,
    )
    manifest = build_profile_lm_cache(
        cache_path=args.output,
        source_root=args.source_root,
        subsets=subsets,
        validation_size=args.validation_size,
        split_seed=args.split_seed,
        key_order=args.key_order,
        key_order_seed=args.key_order_seed,
        workers=workers,
        chunk_size=args.batch_size,
        max_records_per_subset=args.max_records_per_subset,
        force=args.force,
        # The literal line that rebuilds this cache, flags included.
        build_command=shlex.join([*ENTRYPOINT.split(), *sys.argv[1:]]),
    )
    for subset, entry in manifest["subsets"].items():
        splits = entry["splits"]
        print(
            f"  {subset}: {splits['train']['record_count']:,} train / "
            f"{splits['validation']['record_count']:,} validation"
        )


if __name__ == "__main__":
    main()
