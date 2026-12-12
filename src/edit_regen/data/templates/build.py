"""Building the cache: read templates, draw profiles, render, tokenize, publish.

The parent walks the corpora (:mod:`~.corpus`) and hands chunks to workers
(:mod:`~.render`), writes the rows they return to one Arrow stream per split,
and records what was read, drawn, written and dropped in the manifest
(:mod:`~.manifest`). The cache is published atomically, so a directory either
holds a whole build or none.
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
from tqdm.auto import tqdm

from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

from ..cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    atomic_cache_directory,
    run_ordered,
    split_stream_writers,
    write_json,
)
from ..contracts import DEFAULT_MIXTURE, MIXTURES
from ..profiles.address_parts import MAX_UNPARSEABLE_ADDRESS_SHARE
from ..profiles.pool import materialize_pool, profile_cache_manifests, require_profile_cache
from ..profiles.source import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    SPLITS,
)
from .corpus import (
    ALL_LANGUAGES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_RENDERS_PER_DOCUMENT,
    DEFAULT_SEED,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_VALIDATION_PERCENT,
    iter_template_chunks,
    sample_source_indices,
    template_shards,
)
from .dataset import PRECOMPUTE_COMMAND, text_profile_arrow_schema
from .manifest import build_manifest
from .render import init_worker, render_chunk

# The model reads each document once, one position per source token, and
# decodes a replacement from the upsample_factor CTC frames each of its span's
# tokens expands into. A document whose replacement in any field needs a larger
# factor than this is rejected (skipped.replacement_too_long), so the cache
# loads at model.architecture.upsample_factor equal to it. At 10 a replacement
# may run ten times its span's source length, which is what keeps the long
# composed addresses and spelled-out dates this mixture writes.
DEFAULT_UPSAMPLE_FACTOR = 10
# Qwen3 has 40,960 positions; the profile prefix takes a few of them. A document
# longer than this is dropped (skipped.document_too_long) rather than aborting a
# run hours in. No real template comes close. 0 disables.
DEFAULT_MAX_DOCUMENT_TOKENS = 40_000
DEFAULT_CACHE_ROOT = "data/profile_conditioned_templates"
# The data mixture this package renders, as the directory name records it. It
# is not the algorithm version: the algorithm is what the reader refuses on
# (`dataset.TEMPLATE_ALGORITHM`), and a directory's suffix has never tracked it.
MIXTURE_GENERATION = DEFAULT_MIXTURE
# A build renders one mixture (`contracts.MIXTURES`): its profile schema is the
# prefix and the draws, its taxonomy the placeholder types it edits. A mixture
# other than the default names its caches in place of the generation.
#
# Target profiles in every row's prefix. One is the recipe; more is the
# several-person layout: the profiles joined by newlines and closed by the one
# EOS, profile k being what person k is rewritten towards, a person past the
# last profile wrapping around, and positions no person reaches holding
# distractors (`values.prepare_document`).
DEFAULT_PREFIX_PROFILES = 1


def cache_directory_name(*, language: str = DEFAULT_LANGUAGE,
                         sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
                         seed: int = DEFAULT_SEED,
                         renders_per_document: int = DEFAULT_RENDERS_PER_DOCUMENT,
                         upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
                         validation_percent: int = DEFAULT_VALIDATION_PERCENT,
                         limit_per_source: int | None = None,
                         insert_ip: bool = False,
                         sample_documents: int | None = None,
                         mixture: str = MIXTURE_GENERATION,
                         persons: bool = False,
                         prefix_profiles: int = DEFAULT_PREFIX_PROFILES,
                         root: str | Path = DEFAULT_CACHE_ROOT) -> str:
    """Where a build writes, named for how it differs from the defaults.

    The defaults are the mixture, so a cache built from them carries no option
    in its name at all; every deviation appends one token, in a fixed order, so
    two caches that differ cannot collide and a name says what it was built
    with. ``--output`` still overrides the whole thing.
    """
    stem = "_".join(sorted(sources)) if set(sources) != set(DEFAULT_TEMPLATE_SOURCES) \
        else "openpii_privasis"
    tag = "multilingual" if language == ALL_LANGUAGES else str(language)
    parts = [f"{stem}_{tag}_{mixture}"]
    if int(renders_per_document) != DEFAULT_RENDERS_PER_DOCUMENT:
        parts.append(f"x{int(renders_per_document)}")
    if int(upsample_factor) != DEFAULT_UPSAMPLE_FACTOR:
        parts.append(f"upsample{int(upsample_factor)}")
    if int(seed) != DEFAULT_SEED:
        parts.append(f"seed{int(seed)}")
    if int(validation_percent) != DEFAULT_VALIDATION_PERCENT:
        parts.append(f"val{int(validation_percent)}")
    if limit_per_source is not None:
        parts.append(f"limit{int(limit_per_source)}")
    if persons:
        parts.append("persons")
    if int(prefix_profiles) != DEFAULT_PREFIX_PROFILES:
        parts.append(f"profiles{int(prefix_profiles)}")
    if insert_ip:
        parts.append("ip")
    if sample_documents is not None:
        parts.append(f"n{int(sample_documents)}")
    return str(Path(root) / "_".join(parts))


def build_template_profile_cache(
    *,
    cache_path: str | Path,
    templates_root: str | Path = DEFAULT_TEMPLATES_ROOT,
    sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
    language: str = DEFAULT_LANGUAGE,
    profile_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    # Paired with no pool cache by default. A template cache is not built from
    # one -- the profiles are drawn from the raw pool under `profile_root` and
    # split by `validation_size`/`split_seed` here -- and nothing trained on a
    # template cache reads one: `regen_new_better` is stock Qwen3 plus this
    # data, and evaluates on this cache's own validation split. Naming a cache
    # asks for the two to be checked to hold out the same profiles, which is
    # what a build whose model also draws profiles from that cache wants.
    profile_cache: str | Path | None = None,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    validation_percent: int = DEFAULT_VALIDATION_PERCENT,
    seed: int = DEFAULT_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    renders_per_document: int = DEFAULT_RENDERS_PER_DOCUMENT,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    limit_per_source: int | None = None,
    insert_ip: bool = False,
    sample_documents: int | None = None,
    mixture: str = MIXTURE_GENERATION,
    persons_root: str | Path | None = None,
    prefix_profiles: int = DEFAULT_PREFIX_PROFILES,
    force: bool = False,
    build_command: str = PRECOMPUTE_COMMAND,
) -> dict[str, Any]:
    """Build the template-profile cache and publish it atomically.

    ``persons_root`` reads each row the multiperson templates hold from there,
    with its order persons; ``prefix_profiles`` is how many target profiles
    every row's prefix carries.
    """
    from src.edit_regen.models.regen import RegenTokenizer

    _check_options(sources=sources, subsets=subsets, validation_percent=validation_percent,
                   chunk_size=chunk_size, upsample_factor=upsample_factor,
                   renders_per_document=renders_per_document,
                   max_document_tokens=max_document_tokens, sample_documents=sample_documents,
                   mixture=mixture, prefix_profiles=prefix_profiles)
    # Before the tokenizer download and the minutes of materializing, so a cache
    # that names a pool cache which is not there refuses in a second.
    require_profile_cache(None if profile_cache is None else Path(profile_cache), subsets)
    templates_root = Path(templates_root).resolve()
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    persons_root = None if persons_root is None else Path(persons_root).resolve()
    schema = MIXTURES[mixture].schema
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                          use_fast=True)
    shards_by_source = {source: template_shards(templates_root, source) for source in sources}
    started = time.monotonic()
    selected = sample = None
    if sample_documents is not None:
        selected, eligible = sample_source_indices(
            shards_by_source, language=language, count=int(sample_documents), seed=int(seed))
        sample = {"count": int(sample_documents), "eligible": eligible}
        print(f"Sampled {len(selected):,} of {eligible:,} eligible templates", flush=True)

    with atomic_cache_directory(destination, force=force) as staging, \
            tempfile.TemporaryDirectory(prefix=".pool-", dir=destination.parent) as pool_dir:
        print("Materializing the profile pool for random access ...", flush=True)
        pool = materialize_pool(profile_root, subsets, Path(pool_dir), schema.keys)
        cache_manifests = profile_cache_manifests(
            None if profile_cache is None else Path(profile_cache), subsets,
            validation_size=int(validation_size), split_seed=int(split_seed),
            record_counts={subset: entry["record_count"] for subset, entry in pool.items()},
        )
        worker_config = {
            "pool_paths": {subset: str(entry["path"]) for subset, entry in pool.items()},
            "keys": list(schema.keys), "validation_size": int(validation_size),
            "split_seed": int(split_seed), "seed": int(seed),
            "validation_percent": int(validation_percent),
            "renders_per_document": int(renders_per_document),
            "upsample_factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens),
            "insert_ip": bool(insert_ip),
            "mixture": mixture,
            "prefix_profiles": int(prefix_profiles),
        }
        chunks = iter_template_chunks(shards_by_source, language=language,
                                      chunk_size=int(chunk_size), limit=limit_per_source,
                                      selected=selected, persons_root=persons_root)
        counts, maxima, written = _render_splits(staging, chunks, workers=workers,
                                                 worker_config=worker_config)
        languages = sorted({
            key.split("documents_language_", 1)[1] for key in counts
            if "documents_language_" in key
        })
        manifest = build_manifest(
            counts=counts, maxima=maxima, written=written, languages=languages, qwen=qwen,
            schema=schema, templates_root=templates_root, profile_root=profile_root,
            language=language, shards_by_source=shards_by_source, pool=pool,
            cache_manifests=cache_manifests, seed=seed, validation_size=validation_size,
            split_seed=split_seed, validation_percent=validation_percent,
            renders_per_document=renders_per_document, upsample_factor=upsample_factor,
            max_document_tokens=max_document_tokens, limit_per_source=limit_per_source,
            insert_ip=insert_ip, sample=sample, build_command=build_command,
            mixture=mixture, persons_root=persons_root, prefix_profiles=prefix_profiles,
        )
        _refuse_unparseable_addresses(manifest["address_parse"])
        write_json(staging / CACHE_MANIFEST_FILENAME, manifest)

    total = sum(written.values())
    elapsed = time.monotonic() - started
    print(
        f"{total:,} rows ({written['train']:,} train / {written['validation']:,} validation), "
        f"{sum(manifest['skipped'].values()):,} templates skipped, in {elapsed / 60:.1f} min "
        f"-> {destination}",
        flush=True,
    )
    return manifest


def _check_options(*, sources: Sequence[str], subsets: Sequence[str], validation_percent: int,
                   chunk_size: int, upsample_factor: int, renders_per_document: int,
                   max_document_tokens: int, sample_documents: int | None, mixture: str,
                   prefix_profiles: int) -> None:
    """Refuse an impossible build before anything is downloaded or read."""
    if not sources or not subsets:
        raise ValueError("at least one template source and one profile subset are required")
    if not 0 <= int(validation_percent) < 100:
        raise ValueError("validation_percent must be in [0, 100)")
    if int(chunk_size) <= 0:
        raise ValueError("chunk_size must be positive")
    if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
        raise ValueError("upsample_factor must be a positive integer")
    if isinstance(renders_per_document, bool) or int(renders_per_document) < 1:
        raise ValueError("renders_per_document must be a positive integer")
    if int(max_document_tokens) < 0:
        raise ValueError("max_document_tokens must be non-negative (0 disables the cap)")
    if sample_documents is not None and int(sample_documents) < 1:
        raise ValueError("sample_documents must be a positive integer")
    if mixture not in MIXTURES:
        raise ValueError(f"Unknown mixture {mixture!r}; known: {sorted(MIXTURES)}")
    if isinstance(prefix_profiles, bool) or int(prefix_profiles) < 1:
        raise ValueError("prefix_profiles must be a positive integer")


def _render_splits(staging: Path, chunks, *, workers: int, worker_config: Mapping[str, Any],
                   ) -> tuple[Counter, dict[str, dict[str, int]], dict[str, int]]:
    """Render every chunk into one Arrow stream per split under ``staging``.

    Returns the workers' summed tallies, their per-split maxima and the rows
    written per split, after checking every stream reopens with that many rows.
    """
    arrow_schema = text_profile_arrow_schema()
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    written = {split: 0 for split in SPLITS}
    paths = {split: staging / f"{split}.arrow" for split in SPLITS}
    with split_stream_writers(paths, arrow_schema) as writers:
        bar = tqdm(desc="rendering templates", unit="doc", unit_scale=True, smoothing=0.05,
                   mininterval=2.0, dynamic_ncols=True, file=sys.stderr)

        def consume(results) -> None:
            expected_chunk = 0
            for chunk_index, records, chunk_counts, chunk_maxima in results:
                if chunk_index != expected_chunk:
                    raise RuntimeError(
                        f"Results out of order: expected chunk {expected_chunk}, "
                        f"got {chunk_index}"
                    )
                expected_chunk += 1
                counts.update(chunk_counts)
                for split in SPLITS:
                    for key, value in chunk_maxima[split].items():
                        maxima[split][key] = max(maxima[split].get(key, 0), value)
                    if records[split]:
                        writers[split].write_batch(
                            pa.RecordBatch.from_pylist(records[split], schema=arrow_schema)
                        )
                        written[split] += len(records[split])
                bar.update(sum(len(records[split]) for split in SPLITS)
                           + sum(value for key, value in chunk_counts.items()
                                 if key.startswith("skipped_")))

        with bar:
            run_ordered(render_chunk, chunks, consume, workers=workers,
                        initializer=init_worker, initargs=(worker_config,))

    for split in SPLITS:
        if len(ArrowRows(paths[split])) != written[split]:
            raise RuntimeError(f"{split}: Arrow row count changed after reopening")
    return counts, maxima, written


def _refuse_unparseable_addresses(address_parse: Mapping[str, Mapping[str, int]]) -> None:
    """Refuse a build whose pool subsets stopped stating addresses the parser can cut."""
    refused = {
        subset: entry["unparseable"] / entry["draws"]
        for subset, entry in address_parse.items()
        if entry["draws"]
        and entry["unparseable"] / entry["draws"] > MAX_UNPARSEABLE_ADDRESS_SHARE
    }
    if refused:
        raise RuntimeError(
            "The pool's addresses no longer have the shape `split_address` reads: "
            + "; ".join(f"{subset} {share:.3%} unparseable"
                        for subset, share in sorted(refused.items()))
            + f" (at most {MAX_UNPARSEABLE_ADDRESS_SHARE:.1%} allowed). Every street, "
            "building number and address shape is rendered from those parts, so this "
            "would silently drop the rows it cannot cut."
        )


__all__ = [
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_MAX_DOCUMENT_TOKENS",
    "DEFAULT_PREFIX_PROFILES",
    "DEFAULT_UPSAMPLE_FACTOR",
    "MIXTURE_GENERATION",
    "build_template_profile_cache",
    "cache_directory_name",
]
