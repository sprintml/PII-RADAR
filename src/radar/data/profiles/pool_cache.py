"""Qwen-tokenized cache over the 10.67M-profile pool.

The source text is read directly from parquet and tokenized in one pass: no
intermediate cache and no decode round trip over ten million rows. A cache
row's ``input_ids`` is exactly the profile prefix the text-conditioned PII-RADAR
model was trained on, which is what the Hub model samples from. ``source_id``
carries the pool's ``profile_id``; ``source`` is not serialized and not stored,
because it is constant within a subset and is implied by the subset directory.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.radar.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

from ..cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    atomic_cache_directory,
    run_ordered,
    source_identity,
    split_stream_writers,
    source_identity_problem,
    tokenizer_fingerprint,
    write_json,
)
from ..contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_SCHEMA,
)
from .serialization import annotate_offsets, render_profile
from .source import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    IDENTITY_COLUMN,
    SPLITS,
    group_missing_columns,
    iter_source_chunks,
    require_source_columns,
    shard_missing_columns,
    shard_row_counts,
    subset_shards,
    validation_flags,
)
from .synthesis import render_row_normalizer


POOL_CACHE_SCHEMA_VERSION = 1
POOL_CACHE_ALGORITHM = "10m-profiles-qwen-rendered-v1"
POOL_CACHE_DATA_FILENAMES = {"train": "train.arrow", "validation": "validation.arrow"}
DEFAULT_CHUNK_SIZE = 4096
UINT32_MAX = 2**32 - 1


def pool_arrow_schema() -> pa.Schema:
    """The on-disk row layout the pool cache is written in.

    Readers select columns by name, so a cache built before the encoder
    columns were dropped still reads: nothing surviving compares schemas.
    """
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("qwen_length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
        ]
    )


def _qwen_tokenizer() -> PreTrainedTokenizerBase:
    qwen = AutoTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True, padding_side="left"
    )
    if qwen.pad_token_id is None:
        qwen.pad_token_id = qwen.eos_token_id
    return qwen


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(keys: tuple[str, ...], subset: str | None = None) -> None:
    """Load one tokenizer per worker process."""
    _WORKER["normalize"] = None if subset is None else render_row_normalizer(subset)[1]
    # Each worker tokenizes single-threaded; the parallelism is the pool.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _WORKER.update(qwen=_qwen_tokenizer(), keys=keys)


def _tokenize_rows(
    payload: tuple[int, list[dict[str, Any]]],
) -> tuple[int, list[dict], list[int]]:
    """Render and tokenize one chunk of parquet rows.

    Returns the chunk's ordinal alongside its records so the parent can assert
    that results arrive in source order, plus one per-field count of the rows
    that actually rendered a value for that field. The counts are accumulated
    here rather than in the parent because the parent would have to walk every
    token of every row to recover them.
    """
    chunk_index, rows = payload
    qwen: PreTrainedTokenizerBase = _WORKER["qwen"]
    keys: tuple[str, ...] = _WORKER["keys"]
    normalize = _WORKER.get("normalize")

    texts: list[str] = []
    spans_per_row = []
    for row in rows:
        try:
            if normalize is not None:
                row = normalize(row)
            text, spans = render_profile(row, keys)
        except ValueError as error:
            raise ValueError(
                f"Invalid pool profile {row.get(IDENTITY_COLUMN)!r}: {error}"
            ) from error
        texts.append(text)
        spans_per_row.append(spans)

    # One value span per rendered field, so counting them counts the rows that
    # carried that field. A field absent from the parquet, or null in every
    # row, lands here as a zero and is reported by the build.
    field_fill = [0] * len(keys)
    for spans in spans_per_row:
        for _, _, role, field_id in spans:
            if role == PROFILE_TOKEN_ROLE_VALUE:
                field_fill[field_id] += 1

    tokenized = qwen(texts, add_special_tokens=False, return_offsets_mapping=True)
    eos_token_id = qwen.eos_token_id
    if eos_token_id is None:
        raise RuntimeError("The Qwen tokenizer must define an EOS token")

    records: list[dict[str, Any]] = []
    for row, spans, values, offsets in zip(
        rows,
        spans_per_row,
        tokenized["input_ids"],
        tokenized["offset_mapping"],
        strict=True,
    ):
        identity = str(row[IDENTITY_COLUMN])
        values = [int(value) for value in values]
        if len(values) != len(offsets):
            raise ValueError(f"Profile {identity} has misaligned token offsets")
        roles, field_ids = annotate_offsets(offsets, spans, source_index=identity)
        values.append(int(eos_token_id))
        roles.append(PROFILE_TOKEN_ROLE_OTHER)
        field_ids.append(PROFILE_NO_FIELD_ID)
        if any(value < 0 or value > UINT32_MAX for value in values):
            raise ValueError(f"Profile {identity} has a token outside uint32")
        records.append(
            {
                "source_index": int(row["_source_index"]),
                "source_id": identity,
                "qwen_length": len(values),
                "input_ids": values,
                "profile_token_roles": roles,
                "profile_field_ids": field_ids,
            }
        )
    return chunk_index, records, field_fill


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def build_pooled_profile_cache(
    *,
    cache_path: str | Path,
    source_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_records_per_subset: int | None = None,
    force: bool = False,
    build_command: str = "bash bash_scripts/cache/precompute_10m_profiles.bash",
) -> dict[str, Any]:
    """Build one cache directory per subset and publish them atomically."""
    schema = TEN_M_PROFILE_SCHEMA
    source_root = Path(source_root).resolve()
    workers = max(1, int(workers))
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if int(validation_size) < 0:
        raise ValueError("validation_size must be non-negative")
    if max_records_per_subset is not None and int(max_records_per_subset) <= 0:
        raise ValueError("max_records_per_subset must be positive when provided")
    if not subsets:
        raise ValueError("at least one subset must be selected")

    # Fingerprint the tokenizer in the parent so the manifest records exactly
    # what the workers will load.
    qwen = _qwen_tokenizer()
    common_manifest = {
        "complete": True,
        "schema_version": POOL_CACHE_SCHEMA_VERSION,
        "algorithm": POOL_CACHE_ALGORITHM,
        "build_command": build_command,
        "profile_schema": schema.name,
        "profile_keys": list(schema.keys),
        # The schema's own grammar, not the module default: the 10M pool
        # renders the compact `plain-key-value-v2`, and a cache built under one
        # grammar must never load as the other.
        "profile_serialization": schema.serialization,
        "qwen_repository": QWEN_REPOSITORY,
        "qwen_revision": QWEN_REVISION,
        "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
        "split_seed": int(split_seed),
        "validation_size": int(validation_size),
    }

    cache_root = Path(cache_path).resolve()
    columns = [IDENTITY_COLUMN, *schema.keys]
    subset_manifests: dict[str, dict[str, Any]] = {}
    for subset in subsets:
        subset_manifests[subset] = _build_one_subset(
            subset=subset,
            source_root=source_root,
            destination=cache_root / subset,
            columns=columns,
            keys=schema.keys,
            validation_size=int(validation_size),
            split_seed=int(split_seed),
            workers=workers,
            chunk_size=chunk_size,
            limit=(
                None if max_records_per_subset is None else int(max_records_per_subset)
            ),
            force=force,
            common_manifest=common_manifest,
        )

    root_path = cache_root / CACHE_MANIFEST_FILENAME
    root_manifest = {
        **common_manifest,
        "subsets": {
            **_recorded_subsets(root_path, schema.name),
            **{
                subset: {
                    "directory": subset,
                    "row_normalizer": manifest["row_normalizer"],
                    "splits": manifest["splits"],
                    "source_record_count": manifest["source"]["record_count"],
                    "field_fill": manifest["field_fill"],
                }
                for subset, manifest in subset_manifests.items()
            },
        },
    }
    cache_root.mkdir(parents=True, exist_ok=True)
    write_json(root_path, root_manifest)
    return root_manifest


def _recorded_subsets(root_path: Path, schema_name: str) -> dict[str, Any]:
    """The subsets an earlier build of this schema recorded in the root manifest.

    Rebuilding one subset must not erase the root manifest's record of the
    other, whose data directory is still on disk and still loadable.
    """
    if not root_path.is_file():
        return {}
    try:
        previous = json.loads(root_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous = {}
    if previous.get("profile_schema") == schema_name:
        return dict(previous.get("subsets") or {})
    return {}


def _build_one_subset(
    *,
    subset: str,
    source_root: Path,
    destination: Path,
    columns: Sequence[str],
    keys: tuple[str, ...],
    validation_size: int,
    split_seed: int,
    workers: int,
    chunk_size: int,
    limit: int | None,
    force: bool,
    common_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    shards = subset_shards(source_root, subset)
    require_source_columns(shards, columns)
    total = sum(shard_row_counts(shards))
    if limit is not None:
        total = min(total, limit)
    held_out = validation_flags(total, validation_size, split_seed)
    started = time.monotonic()

    with atomic_cache_directory(destination, force=force) as staging:
        counts, field_fill, token_total = _write_splits(
            staging, subset=subset, shards=shards, columns=columns, keys=keys,
            held_out=held_out, total=total, workers=workers, chunk_size=chunk_size,
            limit=limit,
        )
        written = counts["train"] + counts["validation"]
        if written != total:
            raise RuntimeError(f"{subset}: wrote {written} of {total} rows")
        splits = _reopened_splits(staging, subset, counts)
        manifest = {
            **common_manifest,
            "subset": subset,
            "row_normalizer": render_row_normalizer(subset)[0],
            # Rows that rendered each field, so a reader can tell a genuinely
            # sparse field from one the source stopped exporting without
            # walking the tokens of ten million rows.
            "field_fill": {
                key: int(filled) for key, filled in zip(keys, field_fill, strict=True)
            },
            "source": {
                "root": str(source_root / subset),
                "record_count": total,
                # include_hash so the record is verifiable later: mtime is not
                # preserved by scp/rsync, and the whole source is only ~1.4 GB,
                # so hashing costs seconds at build time.
                "shards": [
                    source_identity(path, include_hash=True) for path in shards
                ],
            },
            "splits": splits,
        }
        write_json(staging / CACHE_MANIFEST_FILENAME, manifest)

    _print_summary(subset, keys=keys, field_fill=field_fill, counts=counts,
                   token_total=token_total, elapsed=time.monotonic() - started,
                   destination=destination)
    return manifest


def _reopened_splits(staging: Path, subset: str, counts: Mapping[str, int]) -> dict[str, Any]:
    """Each split file's manifest entry, after checking it reopens with its rows."""
    split_metadata = {}
    for split in SPLITS:
        data_path = staging / POOL_CACHE_DATA_FILENAMES[split]
        if len(ArrowRows(data_path)) != counts[split]:
            raise RuntimeError(
                f"{subset}/{split}: Arrow row count changed after reopening"
            )
        split_metadata[split] = {
            "filename": POOL_CACHE_DATA_FILENAMES[split],
            "record_count": counts[split],
        }
    return split_metadata


def _print_summary(subset: str, *, keys: Sequence[str], field_fill: Sequence[int],
                   counts: Mapping[str, int], token_total: int, elapsed: float,
                   destination: Path) -> None:
    written = counts["train"] + counts["validation"]
    empty = [key for key, filled in zip(keys, field_fill, strict=True) if not filled]
    if empty:
        # The column was there (require_source_columns passed) but held no
        # value in any row, so its layout-vector slot is dead weight.
        print(
            f"[{subset}] WARNING: no row carried a value for "
            f"{', '.join(empty)}; {len(empty)} of {len(keys)} fields are "
            "absent from every profile in this subset",
            flush=True,
        )
    print(
        f"[{subset}] {written:,} profiles "
        f"({counts['train']:,} train / {counts['validation']:,} validation) "
        f"in {elapsed / 60:.1f} min, "
        f"{token_total / max(written, 1):.1f} Qwen tokens/profile, "
        f"-> {destination}",
        flush=True,
    )


def _write_splits(
    staging: Path,
    *,
    subset: str,
    shards: Sequence[Path],
    columns: Sequence[str],
    keys: tuple[str, ...],
    held_out: np.ndarray,
    total: int,
    workers: int,
    chunk_size: int,
    limit: int | None,
) -> tuple[dict[str, int], list[int], int]:
    """Tokenize one subset into its split files.

    Returns the rows written per split, the rows that rendered each field and
    the Qwen tokens written in all.
    """
    arrow_schema = pool_arrow_schema()
    token_total = 0
    field_fill = [0] * len(keys)
    counts = {"train": 0, "validation": 0}
    paths = {split: staging / POOL_CACHE_DATA_FILENAMES[split] for split in SPLITS}

    with split_stream_writers(paths, arrow_schema) as writers:
        chunks = iter_source_chunks(shards, columns, chunk_size=chunk_size, limit=limit)
        bar = tqdm(
            total=total,
            desc=f"tokenizing {subset}",
            unit="profile",
            unit_scale=True,
            smoothing=0.05,
            # A redirected Slurm or nohup log gets one line every couple of
            # seconds rather than one per chunk, and still shows a real ETA.
            mininterval=2.0,
            dynamic_ncols=True,
            file=sys.stderr,
        )

        def consume(results) -> None:
            nonlocal token_total
            expected_chunk = 0
            for chunk_index, records, chunk_fill in results:
                for field_id, filled in enumerate(chunk_fill):
                    field_fill[field_id] += filled
                if chunk_index != expected_chunk:
                    raise RuntimeError(
                        "Pool results arrived out of order: expected chunk "
                        f"{expected_chunk}, got {chunk_index}"
                    )
                expected_chunk += 1
                grouped: dict[str, list[dict[str, Any]]] = {
                    "train": [],
                    "validation": [],
                }
                for record in records:
                    split = (
                        "validation"
                        if held_out[record["source_index"]]
                        else "train"
                    )
                    grouped[split].append(record)
                    token_total += record["qwen_length"]
                for split, rows in grouped.items():
                    if not rows:
                        continue
                    writers[split].write_batch(
                        pa.RecordBatch.from_pylist(rows, schema=arrow_schema)
                    )
                    counts[split] += len(rows)
                bar.update(len(records))

        with bar:
            run_ordered(_tokenize_rows, chunks, consume, workers=workers,
                        initializer=_init_worker, initargs=(keys, subset))
    return counts, field_fill, token_total


def verify_pool_sources(cache_path: str | Path) -> list[str]:
    """Re-check one subset cache against the source parquet it was built from.

    Deliberately not part of dataset loading: hashing every shard on every rank
    at startup would add minutes to each run, which is why the reader validates
    identity and row counts only. Call this from an audit, or before trusting a
    cache that was copied between machines.

    Returns a list of problems; empty means the sources still match.
    """
    manifest_path = Path(cache_path) / CACHE_MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"cannot read {manifest_path}: {error}"]
    shards = (manifest.get("source") or {}).get("shards") or []
    if not shards:
        return [f"{manifest_path} records no source shards"]
    problems = [problem for stored in shards for problem in _shard_problems(stored)]
    # A rewritten source that dropped a serialized field is the one drift a
    # hash mismatch alone does not explain, and it is the drift that would
    # silently empty a field on the next rebuild.
    keys = manifest.get("profile_keys") or []
    readable = [
        Path(stored["path"])
        for stored in shards
        if stored.get("path") and Path(stored["path"]).is_file()
    ]
    if keys and readable:
        problems.extend(_dropped_column_problems(readable, keys))
    return problems


def _shard_problems(stored: Mapping[str, Any]) -> list[str]:
    """What no longer matches about one recorded source shard: nothing, or one line."""
    path = stored.get("path")
    if not path:
        return ["a shard entry has no recorded path"]
    if "sha256" not in stored:
        return [f"{path} was recorded without a content hash"]
    try:
        problem = source_identity_problem(source_name=str(path), source_path=path,
                                          stored=stored)
    except OSError as error:
        return [f"{path} cannot be read ({error})"]
    return [] if problem is None else [problem]


def _dropped_column_problems(readable: Sequence[Path], keys: Sequence[str]) -> list[str]:
    """One line per distinct set of serialized fields the source shards stopped carrying.

    A view that stopped exporting a column drops it from all sixteen shards at
    once, and sixteen identical lines only bury the other problems.
    """
    try:
        missing = shard_missing_columns(readable, [IDENTITY_COLUMN, *keys])
    except (OSError, pa.ArrowException) as error:
        return [f"source columns cannot be read ({error})"]
    return [
        f"{len(names)} of {len(readable)} source shards no longer "
        f"have the serialized field(s) {', '.join(absent)} "
        f"(e.g. {names[0]}); rebuilding from them would cache "
        "those fields as empty"
        for absent, names in group_missing_columns(missing).items()
    ]


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "POOL_CACHE_ALGORITHM",
    "POOL_CACHE_DATA_FILENAMES",
    "POOL_CACHE_SCHEMA_VERSION",
    "build_pooled_profile_cache",
    "pool_arrow_schema",
    "verify_pool_sources",
]
