"""Build the template-profile replacement cache (OpenPII + Privasis x 10M pool)."""

from __future__ import annotations

import argparse
import os
import shlex
import sys

from ..contracts import MIXTURES
from ..profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
)
from ..templates import (
    ALL_LANGUAGES,
    DEFAULT_CACHE_ROOT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_DOCUMENT_TOKENS,
    DEFAULT_RENDERS_PER_DOCUMENT,
    DEFAULT_SEED,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_UPSAMPLE_FACTOR,
    DEFAULT_VALIDATION_PERCENT,
    DEFAULT_PERSONS_ROOT,
    DEFAULT_PREFIX_PROFILES,
    MIXTURE_GENERATION,
    build_template_profile_cache,
    cache_directory_name,
)

# The wrapper forwards `"$@"` unchanged, so the entrypoint plus this process's
# own arguments is the command that rebuilds the cache. Recording the arguments
# still matters even though the directory name now encodes the options: it is
# what says which pool root and profile cache a build read.
ENTRYPOINT = "bash bash_scripts/cache/precompute_template_profiles.bash"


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
    parser.add_argument(
        "--language", default=DEFAULT_LANGUAGE,
        help=f"Template language to render, or {ALL_LANGUAGES!r} for every language the "
             "shards carry (default: %(default)s).",
    )
    parser.add_argument("--profile-root", default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--profile-subset", action="append", dest="subsets", choices=list(DEFAULT_SUBSETS),
        help="Repeatable pool subset; defaults to both.",
    )
    parser.add_argument(
        "--profile-cache", default="",
        help="Pair this build with a 10M pool cache, checking that the two hold out "
             "the same profiles. Empty by default: a template cache is built from the "
             "raw pool, not from a pool cache, and nothing trained on one reads a "
             "pool cache.",
    )
    parser.add_argument("--profile-validation-size", type=int, default=DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--profile-split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--validation-percent", type=int, default=DEFAULT_VALIDATION_PERCENT,
        help="Documents whose id hashes below this go to validation (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output", default=None,
        help="Cache directory. Defaults to a name built from the options that differ "
             f"from the defaults, under {DEFAULT_CACHE_ROOT}.",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Render worker processes (default: min(32, available CPUs)).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--renders-per-document", type=int, default=DEFAULT_RENDERS_PER_DOCUMENT,
        help="Render each template this many times, each with its own profile draws, to "
             "spend more of the pool than there are documents (default: %(default)s).",
    )
    parser.add_argument(
        "--upsample-factor", type=int, default=DEFAULT_UPSAMPLE_FACTOR,
        help="Positions per source token in the model's single pass; drop documents whose "
             "replacement in any field needs more (default: %(default)s).",
    )
    parser.add_argument(
        "--max-document-tokens", type=int, default=DEFAULT_MAX_DOCUMENT_TOKENS,
        help="Drop documents longer than this, so they fit Qwen3's positions; 0 keeps "
             "every document (default: %(default)s).",
    )
    parser.add_argument(
        "--limit-per-source", type=int, default=None,
        help="Cap matching templates per source; for smoke builds.",
    )
    parser.add_argument(
        "--insert-ip", action="store_true",
        help="Add one unlabelled IP-address slot per document, in front of a random word "
             "(`templates.insertion`).",
    )
    parser.add_argument(
        "--sample-documents", type=int, default=None,
        help="Render a uniform seeded sample of this many templates across all sources.",
    )
    parser.add_argument(
        "--mixture", default=MIXTURE_GENERATION, choices=list(MIXTURES),
        help="Profile schema and edited placeholder types; `benchmaxx` needs the v2 "
             "templates and the v2 training profiles as roots (default: %(default)s).",
    )
    parser.add_argument(
        "--persons-root", nargs="?", const=DEFAULT_PERSONS_ROOT, default=None,
        help="Read each row the multiperson templates hold from this root, with its order "
             "persons, and give every person a profile pair of its own; with no value, "
             f"{DEFAULT_PERSONS_ROOT}.",
    )
    parser.add_argument(
        "--prefix-profiles", type=int, default=DEFAULT_PREFIX_PROFILES,
        help="Target profiles in every row's prefix, in person order; person k takes "
             "profile (k-1) mod this, and unreached positions hold distractors "
             "(default: %(default)s).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    workers = int(args.workers) if args.workers is not None else min(32, available)
    sources = tuple(args.sources) if args.sources else DEFAULT_TEMPLATE_SOURCES
    subsets = tuple(args.subsets) if args.subsets else DEFAULT_SUBSETS
    output = args.output or cache_directory_name(
        language=args.language, sources=sources, seed=args.seed,
        renders_per_document=args.renders_per_document,
        upsample_factor=args.upsample_factor,
        validation_percent=args.validation_percent,
        limit_per_source=args.limit_per_source,
        insert_ip=args.insert_ip, sample_documents=args.sample_documents,
        mixture=args.mixture, persons=args.persons_root is not None,
        prefix_profiles=args.prefix_profiles,
    )
    print(
        f"Building {output}\n  templates={list(sources)} language={args.language} "
        f"profiles={list(subsets)} workers={workers} chunk={args.batch_size} "
        f"validation_percent={args.validation_percent} "
        f"renders_per_document={args.renders_per_document} "
        f"upsample_factor={args.upsample_factor} "
        f"persons_root={args.persons_root} prefix_profiles={args.prefix_profiles} "
        f"max_document_tokens={args.max_document_tokens or 'unbounded'}",
        flush=True,
    )
    manifest = build_template_profile_cache(
        cache_path=output,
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
        renders_per_document=args.renders_per_document,
        upsample_factor=args.upsample_factor,
        max_document_tokens=args.max_document_tokens,
        limit_per_source=args.limit_per_source,
        insert_ip=args.insert_ip,
        sample_documents=args.sample_documents,
        mixture=args.mixture,
        persons_root=args.persons_root,
        prefix_profiles=args.prefix_profiles,
        force=args.force,
        build_command=shlex.join([*ENTRYPOINT.split(), *sys.argv[1:]]),
    )
    for split, statistics in manifest["statistics"].items():
        print(
            f"  {split}: {statistics.get('documents', 0):,} rows, "
            f"{statistics.get('edit_spans', 0):,} edit spans, "
            f"{statistics.get('date_slots', 0):,} dated, "
            f"{statistics.get('state_shortened', 0):,}/{statistics.get('state_slots', 0):,} "
            "states shortened, "
            f"max {statistics.get('max_document_tokens', 0):,} tokens, "
            f"{statistics.get('copy_only_documents', 0):,} copy-only"
        )
    print(f"  widest replacement needs upsample_factor {manifest['max_required_upsample_factor']} "
          f"(built at {manifest['upsample_factor']})")
    if manifest["skipped"]:
        print(f"  skipped: {manifest['skipped']}")


if __name__ == "__main__":
    main()
