"""Build the template-profile replacement cache (OpenPII + Privasis x 10M pool)."""

from __future__ import annotations

import argparse
import os
import shlex
import sys

from ..profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
)
from ..templates import (
    ALL_LANGUAGES,
    DEFAULT_ANGLOPHONE_PROFILES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_DOCUMENT_TOKENS,
    DEFAULT_PROFILE_CACHE,
    DEFAULT_RENDERS_PER_DOCUMENT,
    DEFAULT_SEED,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_UPSAMPLE_FACTOR,
    DEFAULT_VALIDATION_PERCENT,
    build_template_profile_cache,
)


DEFAULT_OUTPUT = "data/profile_conditioned_templates/openpii_privasis_en_v4"
# The wrapper forwards `"$@"` unchanged, so the entrypoint plus this process's
# own arguments is the command that rebuilds the cache. Recording the
# arguments matters: `--single-persona`, `--ignore-personas`, `--per-persona`
# and `--output` are what tell otherwise identical manifests apart.
ENTRYPOINT = "bash bash_scripts/regen/precompute_template_profiles.bash"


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
    parser.add_argument(
        "--anglophone-profiles", type=int, default=DEFAULT_ANGLOPHONE_PROFILES,
        help="Generated en_GB/en_US/en_CA/en_AU/en_IE profiles drawn alongside the pool's "
             "10.67M rows, which are 1.35%% anglophone; 0 draws none (default: %(default)s).",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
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
        help="Drop documents whose source tokens times the upsample factor exceed this, so "
             "they fit Qwen3's positions; 0 keeps every document (default: %(default)s).",
    )
    # One document has one persona policy; the three were silently combinable
    # before, and `--single-persona --ignore-personas` quietly meant the latter.
    personas = parser.add_mutually_exclusive_group()
    personas.add_argument(
        "--single-persona", action="store_true",
        help="Keep only templates whose every annotation belongs to the subject, so the "
             "document holds no third-party PII to copy.",
    )
    personas.add_argument(
        "--ignore-personas", action="store_true",
        help="Read every document as one person's: every mapped placeholder is an edit, so "
             "the personas a template tells apart share the source and target profile.",
    )
    personas.add_argument(
        "--per-persona", action="store_true",
        help="Give every person in the document their own source and target profile, with "
             "matched sexes, transferred value formats and the person recorded on each span.",
    )
    parser.add_argument(
        "--text-profile", action="store_true",
        help="Write the text-conditioned generation: the target profile in Qwen tokens, closed "
             "by EOS, before each document in input_ids, and no ModernBERT column.",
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
        f"renders_per_document={args.renders_per_document} "
        f"anglophone_profiles={args.anglophone_profiles:,} "
        f"upsample_factor={args.upsample_factor} "
        f"max_document_tokens={args.max_document_tokens or 'unbounded'} "
        f"personas={'per persona' if args.per_persona else 'merged' if args.ignore_personas else 'subject only' if args.single_persona else 'any'} "
        f"profile={'text prefix' if args.text_profile else 'ModernBERT column'}",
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
        anglophone_profiles=args.anglophone_profiles,
        workers=workers,
        chunk_size=args.batch_size,
        renders_per_document=args.renders_per_document,
        upsample_factor=args.upsample_factor,
        max_document_tokens=args.max_document_tokens,
        single_persona=args.single_persona,
        ignore_personas=args.ignore_personas,
        per_persona=args.per_persona,
        text_profile=args.text_profile,
        limit_per_source=args.limit_per_source,
        force=args.force,
        build_command=shlex.join([*ENTRYPOINT.split(), *sys.argv[1:]]),
    )
    for split, statistics in manifest["statistics"].items():
        print(
            f"  {split}: {statistics.get('documents', 0):,} rows, "
            f"{statistics.get('personas', 0):,} personas, "
            f"{statistics.get('edit_spans', 0):,} edit spans, "
            f"max {statistics.get('max_source_tokens', 0):,} source tokens, "
            f"max {statistics.get('max_document_tokens', 0):,} tokens, "
            f"{statistics.get('copy_only_documents', 0):,} copy-only"
        )
    print(f"  widest replacement needs upsample_factor {manifest['max_required_upsample_factor']} "
          f"(built at {manifest['upsample_factor']})")
    if manifest["skipped"]:
        print(f"  skipped: {manifest['skipped']}")


if __name__ == "__main__":
    main()
