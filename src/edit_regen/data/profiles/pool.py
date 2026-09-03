"""Single-stage paired cache over the 10.67M-profile scronion pool.

The Privasis paired cache is built in two stages because its Qwen cache existed
first: :func:`..profiles.paired.build_paired_profile_cache` decodes those token
ids back to text and re-tokenizes them with ModernBERT.  Here the source text is
available directly from parquet, so both tokenizers run on the same rendered
string in one pass.  That avoids a ~22 GB intermediate cache and a full decode
round trip over ten million rows.

The on-disk schema is deliberately identical to the paired Privasis cache
(:func:`..profiles.paired.paired_arrow_schema`), so the collator, the
length-grouped sampler, and the trainers need no changes at all.  ``source_id``
carries the pool's ``profile_id``; ``source`` is not serialized and not stored,
because it is constant within a subset and is implied by the subset directory.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
)

from ..cache_utils import (
    ArrowRows as _ArrowRows,
    CACHE_MANIFEST_FILENAME,
    DatasetIndex,
    atomic_cache_directory,
    open_arrow_cache,
    read_cache_manifest,
    require_manifest_values,
    source_identity,
    tokenizer_fingerprint,
    validate_source_identity,
)
from ..contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_SERIALIZATION,
    PROFILE_TOKEN_ROLE_OTHER,
    TEN_M_PROFILE_SCHEMA,
)
from .paired import QWEN_REPOSITORY, QWEN_REVISION, paired_arrow_schema
from .serialization import annotate_offsets, render_profile


POOL_CACHE_SCHEMA_VERSION = 1
POOL_CACHE_ALGORITHM = "10m-profiles-modernbert-qwen-pairs-v1"
POOL_CACHE_DATA_FILENAMES = {"train": "train.arrow", "validation": "validation.arrow"}
SPLITS = ("train", "validation")

DEFAULT_SOURCE_ROOT = "/storage4/scronion/dataset_training"
DEFAULT_SUBSETS = ("profiles", "mockaroo_profiles")
DEFAULT_VALIDATION_SIZE = 50_000
DEFAULT_SPLIT_SEED = 123
DEFAULT_CHUNK_SIZE = 4096
UINT32_MAX = 2**32 - 1

# The pool's profile_id column is the stable row identity; `source` is dropped
# from both the rendered text and the cache (see the module docstring).
IDENTITY_COLUMN = "profile_id"


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(keys: tuple[str, ...]) -> None:
    """Load one tokenizer pair per worker process."""
    # Each worker tokenizes single-threaded; the parallelism is the pool.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    qwen = AutoTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True, padding_side="left"
    )
    if qwen.pad_token_id is None:
        qwen.pad_token_id = qwen.eos_token_id
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY,
        revision=MODERNBERT_REVISION,
        use_fast=True,
        padding_side="right",
    )
    _WORKER.update(qwen=qwen, encoder=encoder, keys=keys)


def _tokenize_rows(payload: tuple[int, list[dict[str, Any]]]) -> tuple[int, list[dict]]:
    """Render and tokenize one chunk of parquet rows.

    Returns the chunk's ordinal alongside its records so the parent can assert
    that results arrive in source order.
    """
    chunk_index, rows = payload
    qwen: PreTrainedTokenizerBase = _WORKER["qwen"]
    encoder: PreTrainedTokenizerBase = _WORKER["encoder"]
    keys: tuple[str, ...] = _WORKER["keys"]

    texts: list[str] = []
    spans_per_row = []
    for row in rows:
        try:
            text, spans = render_profile(row, keys)
        except ValueError as error:
            raise ValueError(
                f"Invalid pool profile {row.get(IDENTITY_COLUMN)!r}: {error}"
            ) from error
        texts.append(text)
        spans_per_row.append(spans)

    tokenized = qwen(texts, add_special_tokens=False, return_offsets_mapping=True)
    encoded = encoder(
        texts, add_special_tokens=True, padding=False, truncation=False
    )["input_ids"]
    eos_token_id = qwen.eos_token_id
    if eos_token_id is None:
        raise RuntimeError("The Qwen tokenizer must define an EOS token")
    cls_token_id = encoder.cls_token_id
    sep_token_id = encoder.sep_token_id

    records: list[dict[str, Any]] = []
    for row, spans, values, offsets, encoder_ids in zip(
        rows,
        spans_per_row,
        tokenized["input_ids"],
        tokenized["offset_mapping"],
        encoded,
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
        encoder_ids = [int(value) for value in encoder_ids]
        if encoder_ids[0] != cls_token_id or encoder_ids[-1] != sep_token_id:
            raise RuntimeError("ModernBERT native special-token framing changed")
        records.append(
            {
                "source_index": int(row["_source_index"]),
                "source_id": identity,
                "qwen_length": len(values),
                "input_ids": values,
                "profile_token_roles": roles,
                "profile_field_ids": field_ids,
                "encoder_length": len(encoder_ids),
                "encoder_input_ids": encoder_ids,
            }
        )
    return chunk_index, records


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def _subset_shards(source_root: Path, subset: str) -> list[Path]:
    shards = sorted((source_root / subset / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(
            f"No parquet shards under {source_root / subset / 'parquet'}"
        )
    return shards


def _shard_row_counts(shards: Sequence[Path]) -> list[int]:
    """Read row counts from the parquet footers without touching the data."""
    return [pq.ParquetFile(path).metadata.num_rows for path in shards]


def _iter_chunks(
    shards: Sequence[Path],
    columns: Sequence[str],
    *,
    chunk_size: int,
    limit: int | None,
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """Yield ``(chunk_index, rows)`` in stable shard-then-row order.

    ``_source_index`` is the row's global ordinal across the subset's shards,
    which is what makes the split assignment reproducible.
    """
    chunk_index = 0
    source_index = 0
    pending: list[dict[str, Any]] = []
    for path in shards:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=chunk_size, columns=list(columns)
        ):
            for row in batch.to_pylist():
                if limit is not None and source_index >= limit:
                    break
                row["_source_index"] = source_index
                source_index += 1
                pending.append(row)
                if len(pending) >= chunk_size:
                    yield chunk_index, pending
                    chunk_index += 1
                    pending = []
            if limit is not None and source_index >= limit:
                break
        if limit is not None and source_index >= limit:
            break
    if pending:
        yield chunk_index, pending


def _validation_flags(total: int, validation_size: int, split_seed: int) -> np.ndarray:
    """Return a boolean mask selecting the held-out rows.

    A seeded permutation over row ordinals keeps the split reproducible from the
    manifest alone, and independent of how the build was chunked or parallelized.
    """
    if validation_size >= total:
        raise ValueError(
            f"validation_size {validation_size} must be smaller than the subset's "
            f"{total} rows; lower --validation-size or raise --max-records-per-subset"
        )
    flags = np.zeros(total, dtype=bool)
    if validation_size > 0:
        held_out = np.random.default_rng(int(split_seed)).permutation(total)[
            :validation_size
        ]
        flags[held_out] = True
    return flags


def _bounded_imap(pool, function, iterable, *, window: int):
    """``pool.imap`` that keeps at most ``window`` chunks in flight.

    ``Pool.imap`` drains its input as fast as it can, so handing it a generator
    over ten million parquet rows would queue every chunk as a live Python
    object and exhaust memory long before the first result is written.  This
    submits work only as results are consumed, bounding resident rows to
    ``window * chunk_size``.
    """
    pending: deque = deque()
    iterator = iter(iterable)
    for item in iterator:
        pending.append(pool.apply_async(function, (item,)))
        if len(pending) >= window:
            break
    while pending:
        result = pending.popleft().get()
        for item in iterator:
            pending.append(pool.apply_async(function, (item,)))
            break
        yield result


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
    build_command: str = "bash bash_scripts/regen/precompute_10m_profiles.bash",
) -> dict[str, Any]:
    """Build one paired cache directory per subset and publish them atomically."""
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

    # Fingerprint the tokenizers in the parent so the manifest records exactly
    # what the workers will load.
    qwen = AutoTokenizer.from_pretrained(
        QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True, padding_side="left"
    )
    if qwen.pad_token_id is None:
        qwen.pad_token_id = qwen.eos_token_id
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY,
        revision=MODERNBERT_REVISION,
        use_fast=True,
        padding_side="right",
    )
    common_manifest = {
        "complete": True,
        "schema_version": POOL_CACHE_SCHEMA_VERSION,
        "algorithm": POOL_CACHE_ALGORITHM,
        "build_command": build_command,
        "profile_schema": schema.name,
        "profile_keys": list(schema.keys),
        "profile_serialization": PROFILE_SERIALIZATION,
        "qwen_repository": QWEN_REPOSITORY,
        "qwen_revision": QWEN_REVISION,
        "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
        "encoder_repository": MODERNBERT_REPOSITORY,
        "encoder_revision": MODERNBERT_REVISION,
        "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder),
        "encoder_special_tokens": {
            "cls_token_id": encoder.cls_token_id,
            "sep_token_id": encoder.sep_token_id,
            "pad_token_id": encoder.pad_token_id,
        },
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

    # Rebuilding one subset must not erase the root manifest's record of the
    # other, whose data directory is still on disk and still loadable.
    existing: dict[str, Any] = {}
    root_path = cache_root / CACHE_MANIFEST_FILENAME
    if root_path.is_file():
        try:
            previous = json.loads(root_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
        if previous.get("profile_schema") == schema.name:
            existing = dict(previous.get("subsets") or {})
    root_manifest = {
        **common_manifest,
        "subsets": {
            **existing,
            **{
                subset: {
                    "directory": subset,
                    "splits": manifest["splits"],
                    "source_record_count": manifest["source"]["record_count"],
                }
                for subset, manifest in subset_manifests.items()
            },
        },
    }
    cache_root.mkdir(parents=True, exist_ok=True)
    root_path.write_text(
        json.dumps(root_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root_manifest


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
    shards = _subset_shards(source_root, subset)
    shard_rows = _shard_row_counts(shards)
    total = sum(shard_rows)
    if limit is not None:
        total = min(total, limit)
    held_out = _validation_flags(total, validation_size, split_seed)

    arrow_schema = paired_arrow_schema()
    started = time.monotonic()
    token_total = 0
    counts = {"train": 0, "validation": 0}
    context = get_context("spawn")

    with atomic_cache_directory(destination, force=force) as staging:
        writers = {}
        sinks = {}
        try:
            for split in SPLITS:
                sink = pa.OSFile(str(staging / POOL_CACHE_DATA_FILENAMES[split]), "wb")
                sinks[split] = sink
                writers[split] = pa.ipc.new_stream(sink, arrow_schema)

            chunks = _iter_chunks(
                shards, columns, chunk_size=chunk_size, limit=limit
            )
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
                for chunk_index, records in results:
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
                if workers == 1:
                    _init_worker(keys)
                    consume(map(_tokenize_rows, chunks))
                else:
                    pool = context.Pool(
                        processes=workers,
                        initializer=_init_worker,
                        initargs=(keys,),
                    )
                    try:
                        consume(
                            _bounded_imap(
                                pool,
                                _tokenize_rows,
                                chunks,
                                window=workers * 2,
                            )
                        )
                    except BaseException:
                        pool.terminate()
                        raise
                    else:
                        pool.close()
                    finally:
                        pool.join()
        finally:
            for split in list(writers):
                writers[split].close()
            for split in list(sinks):
                sinks[split].close()

        written = counts["train"] + counts["validation"]
        if written != total:
            raise RuntimeError(f"{subset}: wrote {written} of {total} rows")

        split_metadata = {}
        for split in SPLITS:
            data_path = staging / POOL_CACHE_DATA_FILENAMES[split]
            if len(_ArrowRows(data_path)) != counts[split]:
                raise RuntimeError(
                    f"{subset}/{split}: Arrow row count changed after reopening"
                )
            split_metadata[split] = {
                "filename": POOL_CACHE_DATA_FILENAMES[split],
                "record_count": counts[split],
            }

        manifest = {
            **common_manifest,
            "subset": subset,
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
            "splits": split_metadata,
        }
        (staging / CACHE_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    elapsed = time.monotonic() - started
    print(
        f"[{subset}] {written:,} profiles "
        f"({counts['train']:,} train / {counts['validation']:,} validation) "
        f"in {elapsed / 60:.1f} min, "
        f"{token_total / max(written, 1):.1f} Qwen tokens/profile, "
        f"-> {destination}",
        flush=True,
    )
    return manifest


class _SourceMismatch(Exception):
    """Internal signal from the validate_source_identity callback."""


def verify_pool_sources(cache_path: str | Path) -> list[str]:
    """Re-check one subset cache against the source parquet it was built from.

    Deliberately not part of dataset loading: hashing every shard on every rank
    at startup would add minutes to each run, which is why the reader validates
    identity and row counts only. Call this from an audit, or before trusting a
    cache that was copied between machines.

    Returns a list of problems; empty means the sources still match.
    """
    problems: list[str] = []
    manifest_path = Path(cache_path) / CACHE_MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"cannot read {manifest_path}: {error}"]
    shards = (manifest.get("source") or {}).get("shards") or []
    if not shards:
        return [f"{manifest_path} records no source shards"]
    for stored in shards:
        path = stored.get("path")
        if not path:
            problems.append("a shard entry has no recorded path")
            continue
        if "sha256" not in stored:
            problems.append(f"{path} was recorded without a content hash")
            continue
        # validate_source_identity reports through a callback it expects to
        # raise (it keeps checking otherwise, on values it could not read), so
        # collect one problem per shard rather than handing it a plain append.
        def fail(reason: str) -> None:
            raise _SourceMismatch(reason)

        try:
            validate_source_identity(
                source_name=str(path),
                source_path=path,
                stored=stored,
                fail=fail,
            )
        except _SourceMismatch as mismatch:
            problems.append(str(mismatch))
        except OSError as error:
            problems.append(f"{path} cannot be read ({error})")
    return problems


class CachedPooledProfileDataset(TorchDataset):
    """Read and validate one split of a 10M-pool paired cache."""

    def __init__(
        self,
        args,
        cache_path: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase | None = None,
        encoder_tokenizer: PreTrainedTokenizerBase | None = None,
        num_samples: int | None = None,
        precompute_command: str = (
            "bash bash_scripts/regen/precompute_10m_profiles.bash"
        ),
        **kwargs,
    ) -> None:
        del args
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
        self.cache_path = Path(cache_path)
        self.split = split
        self.precompute_command = precompute_command
        self.manifest = read_cache_manifest(self.cache_path, fail=self._cache_error)
        require_manifest_values(
            self.manifest,
            {
                "complete": True,
                "schema_version": POOL_CACHE_SCHEMA_VERSION,
                "algorithm": POOL_CACHE_ALGORITHM,
                "profile_schema": TEN_M_PROFILE_SCHEMA.name,
                "profile_keys": list(TEN_M_PROFILE_SCHEMA.keys),
                "profile_serialization": PROFILE_SERIALIZATION,
                "qwen_repository": QWEN_REPOSITORY,
                "qwen_revision": QWEN_REVISION,
                "encoder_repository": MODERNBERT_REPOSITORY,
                "encoder_revision": MODERNBERT_REVISION,
            },
            fail=self._cache_error,
        )
        if tokenizer is not None and self.manifest.get(
            "qwen_tokenizer_fingerprint"
        ) != tokenizer_fingerprint(tokenizer):
            self._cache_error("Qwen tokenizer fingerprint does not match")
        if encoder_tokenizer is not None and self.manifest.get(
            "encoder_tokenizer_fingerprint"
        ) != tokenizer_fingerprint(encoder_tokenizer):
            self._cache_error("ModernBERT tokenizer fingerprint does not match")

        split_manifest = self.manifest.get("splits", {}).get(split)
        if not isinstance(split_manifest, Mapping):
            self._cache_error(f"manifest has no {split!r} split")
        self._dataset = open_arrow_cache(
            self.cache_path / str(split_manifest.get("filename")),
            schema=paired_arrow_schema(),
            expected_rows=split_manifest.get("record_count"),
            fail=self._cache_error,
            rows_class=_ArrowRows,
        )

        self._index = DatasetIndex.create(
            len(self._dataset),
            num_samples=num_samples,
            n_duplicates=kwargs.get("n_duplicates"),
        )
        # Materialize lengths once for group_by_length sampling. Deep content
        # verification belongs to the build, not to every rank's startup.
        lengths = self._dataset.column_values(
            "qwen_length", stop=self._index.base_length
        )
        self._sequence_lengths = self._index.repeat(
            [int(value) for value in lengths]
        )

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Pooled profile cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return self._sequence_lengths

    @property
    def profile_keys(self) -> tuple[str, ...]:
        """Field vocabulary this split's field ids index into."""
        return tuple(self.manifest["profile_keys"])

    def stable_source_indices(self) -> tuple[int, ...]:
        values = self._dataset.column_values(
            "source_index", stop=self._index.base_length
        )
        return tuple(
            int(values[self._index.resolve(index)]) for index in range(len(self._index))
        )

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._dataset[self._index.resolve(index)]
        qwen_ids = list(row["input_ids"])
        roles = list(row["profile_token_roles"])
        fields = list(row["profile_field_ids"])
        encoder_ids = list(row["encoder_input_ids"])
        if not (len(qwen_ids) == len(roles) == len(fields) == row["qwen_length"]):
            self._cache_error(f"row {index} has misaligned Qwen annotations")
        if len(encoder_ids) != row["encoder_length"]:
            self._cache_error(f"row {index} has a stale encoder length")
        return {
            "source_index": int(row["source_index"]),
            "source_id": str(row["source_id"]),
            "input_ids": qwen_ids,
            "profile_token_roles": roles,
            "profile_field_ids": fields,
            "encoder_input_ids": encoder_ids,
            "encoder_attention_mask": [1] * len(encoder_ids),
        }


__all__ = [
    "DEFAULT_SOURCE_ROOT",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_SUBSETS",
    "DEFAULT_VALIDATION_SIZE",
    "POOL_CACHE_ALGORITHM",
    "CachedPooledProfileDataset",
    "build_pooled_profile_cache",
    "verify_pool_sources",
]
