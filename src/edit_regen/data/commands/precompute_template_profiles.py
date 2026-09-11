"""Build the template-profile replacement cache (OpenPII + Privasis x 10M pool)."""

from __future__ import annotations

import argparse
import os

from ..profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
)
from ..templates import (
    CANVAS_SLOTS_REFERENCE,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_CANVAS_TOKENS,
    DEFAULT_MAX_EDIT_SLOTS,
    DEFAULT_LANGUAGE,
    DEFAULT_PROFILE_CACHE,
    DEFAULT_SEED,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_VALIDATION_PERCENT,
    build_template_profile_cache,
)


DEFAULT_OUTPUT = "data/profile_conditioned_templates/openpii_privasis_en_v1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render OpenPII and Privasis-Zero placeholder templates with independently "
            "sampled 10M profiles into a variable-length replacement cache."
        )
    )
    parser.add_argument("--templates-root", default=DEFAULT_TEMPLATES_ROOT)
    parser.add_argument(
        "--source", action="append", dest="sources", choices=list(DEFAULT_TEMPLATE_SOURCES),
        help="Repeatable template corpus; defaults to every source.",
    )
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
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
    parser.add_argument(
        "--validation-percent", type=int, default=DEFAULT_VALIDATION_PERCENT,
        help="Documents whose id hashes below this go to validation (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Render worker processes (default: min(32, available CPUs)).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--max-canvas-tokens", type=int, default=DEFAULT_MAX_CANVAS_TOKENS,
        help=f"Drop documents whose source tokens plus {CANVAS_SLOTS_REFERENCE} output slots "
             "per edit span exceed this; 0 keeps every document (default: %(default)s).",
    )
    parser.add_argument(
        "--max-edit-slots", type=int, default=DEFAULT_MAX_EDIT_SLOTS,
        help="Drop documents holding a single replacement that needs more canvas slots than "
             "this, so the cache loads at max-edit-slots + 1 slots; 0 keeps every document "
             "(default: %(default)s).",
    )
    parser.add_argument(
        "--limit-per-source", type=int, default=None,
        help="Cap matching templates per source; for smoke builds.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    workers = int(args.workers) if args.workers is not None else min(32, available)
    sources = tuple(args.sources) if args.sources else DEFAULT_TEMPLATE_SOURCES
    subsets = tuple(args.subsets) if args.subsets else DEFAULT_SUBSETS
    print(
        f"Building {args.output}\n  templates={list(sources)} language={args.language} "
        f"profiles={list(subsets)} workers={workers} chunk={args.batch_size} "
        f"validation_percent={args.validation_percent} "
        f"max_canvas_tokens={args.max_canvas_tokens or 'unbounded'} "
        f"max_edit_slots={args.max_edit_slots or 'unbounded'}",
        flush=True,
    )
    manifest = build_template_profile_cache(
        cache_path=args.output,
        templates_root=args.templates_root,
        sources=sources,
        language=args.language,
        profile_root=args.profile_root,
        subsets=subsets,
        profile_cache=args.profile_cache or None,
        validation_size=args.profile_validation_size,
        split_seed=args.profile_split_seed,
        validation_percent=args.validation_percent,
        seed=args.seed,
        workers=workers,
        chunk_size=args.batch_size,
        max_canvas_tokens=args.max_canvas_tokens,
        max_edit_slots=args.max_edit_slots,
        limit_per_source=args.limit_per_source,
        force=args.force,
    )
    for split, statistics in manifest["statistics"].items():
        print(
            f"  {split}: {statistics.get('documents', 0):,} rows, "
            f"{statistics.get('edit_spans', 0):,} edit spans, "
            f"max {statistics.get('max_source_tokens', 0):,} source tokens, "
            f"max {statistics.get(f'max_canvas_at_{CANVAS_SLOTS_REFERENCE}_slots', 0):,} canvas, "
            f"{statistics.get('copy_only_documents', 0):,} copy-only"
        )
    print(f"  canvas: needs {manifest['max_ctc_required_slots'] + 1} ce / "
          f"{manifest['max_ctc_required_slots']} ctc slots")
    if manifest["skipped"]:
        print(f"  skipped: {manifest['skipped']}")


if __name__ == "__main__":
    main()
