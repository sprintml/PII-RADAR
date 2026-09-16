"""SmolLM cache over the 10.67M-profile pool for autoregressive training.

One row is one profile, rendered in the pool's own compact grammar and framed
``[BOS] key:value; key:value ... [EOS]`` -- an ordinary causal-LM example with
no conditioning, no canvas and no alignment contract.  The only thing that is
not the pool cache's rendering is the **key order**: each profile draws its own
permutation of the schema's fields from its own seeded stream, so a value's
field has to be read off its key rather than its position, and the corpus holds
ten million distinct orderings instead of one.

The permutation is drawn at build time because the token sequence depends on
it: a pre-tokenized cache can only hold one ordering per row, and at one epoch
-- which is what the corpus is sized for -- re-permuting would buy nothing.
``--key-order schema`` builds the unshuffled ablation from the same code.

Two things this module must do that the pool builder does not, both because the
rendered key order is a permutation rather than the schema's own:

* the grammar is passed explicitly.  :func:`grammar_for_keys` looks the schema
  up by *exact* key tuple, so a permutation matches nothing and would silently
  fall back to ``plain-key-value-v1`` (``": "``), rendering a corpus in a
  grammar the pool never used;
* the field ids that :func:`render_profile` emits are positions in the caller's
  key order, so they are remapped back to canonical schema indices before they
  are stored.  Everything downstream -- per-field reporting, the memorization
  index -- indexes by schema field, not by where the field happened to land.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections.abc import Mapping, Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pyarrow as pa
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.edit_regen.config.arguments import SMOLLM_REPOSITORY, SMOLLM_REVISION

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
)
from ..contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_SCHEMA,
)
from .pool import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    IDENTITY_COLUMN,
    ROW_NORMALIZERS,
    SPLITS,
    UINT32_MAX,
    bounded_imap,
    iter_source_chunks,
    require_source_columns,
    row_normalizer_name,
    shard_row_counts,
    subset_shards,
    validation_flags,
)
from .serialization import annotate_offsets, render_profile


PROFILE_LM_CACHE_SCHEMA_VERSION = 1
PROFILE_LM_CACHE_ALGORITHM = "10m-profiles-smollm-shuffled-keys-v1"
PROFILE_LM_DATA_FILENAMES = {"train": "train.arrow", "validation": "validation.arrow"}

KEY_ORDER_SHUFFLED = "shuffled"
KEY_ORDER_SCHEMA = "schema"
KEY_ORDERS = (KEY_ORDER_SHUFFLED, KEY_ORDER_SCHEMA)
DEFAULT_KEY_ORDER_SEED = 4242

# What the manifest records, and what a reader is entitled to assume from it.
KEY_ORDER_POLICIES = {
    KEY_ORDER_SHUFFLED: (
        "one permutation of the schema's fields per profile, drawn from its own "
        "seeded stream keyed by (key_order_seed, subset, source_index); fields "
        "the row does not state are skipped after the draw, so the permutation "
        "is over the schema and the rendering is over the stated fields"
    ),
    KEY_ORDER_SCHEMA: (
        "no permutation: every profile is rendered in schema order, as the "
        "pool cache renders it (the ablation of the shuffle)"
    ),
}

BUILD_COMMAND = "bash bash_scripts/regen/precompute_profile_lm.bash"


def profile_lm_arrow_schema() -> pa.Schema:
    """The on-disk row layout every profile-LM reader and writer shares.

    ``field_order`` is the drawn permutation as canonical schema indices, all
    twenty-one of them whether or not the row states the field: it is the draw,
    not the rendering, so a reader can reproduce the build from the seed alone
    and a schema-order cache is recognizable without decoding a token.
    """
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
            pa.field("field_order", pa.list_(pa.int8()), nullable=False),
        ]
    )


# SmolLM declares one token, `<|endoftext|>` (id 0), as bos, eos, unk *and*
# pad. That is fatal here: `DataCollatorForLanguageModeling` masks labels by
# value (`labels[labels == pad_token_id] = -100`), so every row's real EOS
# would be masked as if it were padding and the model would never be trained
# to stop -- it would generate a profile and then run straight into the next
# one. `<|im_end|>` is a reserved special token the profile grammar cannot
# produce, so padding it keeps EOS supervised.
PROFILE_LM_PAD_TOKEN = "<|im_end|>"


def load_profile_lm_tokenizer() -> PreTrainedTokenizerBase:
    """The pinned SmolLM tokenizer, framed the way training will frame it.

    Right padding, because teacher forcing is what reads this cache: Llama
    derives positions from ``cache_position`` rather than from the attention
    mask, so left padding would give every padded row the wrong positions.
    Padding is a token of its own; see :data:`PROFILE_LM_PAD_TOKEN`.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        SMOLLM_REPOSITORY,
        revision=SMOLLM_REVISION,
        use_fast=True,
        padding_side="right",
    )
    pad_id = tokenizer.convert_tokens_to_ids(PROFILE_LM_PAD_TOKEN)
    if pad_id is None or pad_id == tokenizer.unk_token_id:
        raise RuntimeError(
            f"{SMOLLM_REPOSITORY} has no {PROFILE_LM_PAD_TOKEN!r} to pad with; "
            "padding with EOS would mask every EOS label"
        )
    tokenizer.pad_token = PROFILE_LM_PAD_TOKEN
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise RuntimeError("the profile LM's pad token must differ from EOS")
    return tokenizer


def field_permutation(
    keys: Sequence[str], *, key_order: str, seed: int, subset: str, source_index: int
) -> list[int]:
    """Canonical field indices in the order this profile renders them.

    The stream is keyed by the row's own identity, the way the replacement
    warmup keys its orderings, so a rebuild reproduces the corpus row for row
    and a row's order does not depend on how the build was chunked.
    """
    order = list(range(len(keys)))
    if key_order == KEY_ORDER_SCHEMA:
        return order
    if key_order != KEY_ORDER_SHUFFLED:
        raise ValueError(f"key_order must be one of {KEY_ORDERS}; got {key_order!r}")
    random.Random(f"{seed}:{subset}:{source_index}:order").shuffle(order)
    return order


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(config: Mapping[str, Any]) -> None:
    """Load one tokenizer per worker process."""
    entry = ROW_NORMALIZERS.get(config["subset"])
    _WORKER["normalize"] = None if entry is None else entry[1]
    # Each worker tokenizes single-threaded; the parallelism is the pool.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = load_profile_lm_tokenizer()
    _WORKER.update(
        tokenizer=tokenizer,
        keys=tuple(config["keys"]),
        subset=str(config["subset"]),
        key_order=str(config["key_order"]),
        key_order_seed=int(config["key_order_seed"]),
        bos_token_id=int(tokenizer.bos_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        pad_token_id=int(tokenizer.pad_token_id),
    )


def _render_chunk(
    payload: tuple[int, list[dict[str, Any]]],
) -> tuple[int, list[dict], list[int]]:
    """Render, permute and tokenize one chunk of parquet rows.

    Returns the chunk's ordinal so the parent can assert results arrive in
    source order, plus one per-field count of the rows that rendered a value
    for that field -- counted here because the parent would otherwise walk
    every token of every row to recover them.
    """
    chunk_index, rows = payload
    tokenizer: PreTrainedTokenizerBase = _WORKER["tokenizer"]
    keys: tuple[str, ...] = _WORKER["keys"]
    subset: str = _WORKER["subset"]
    key_order: str = _WORKER["key_order"]
    key_order_seed: int = _WORKER["key_order_seed"]
    bos_token_id: int = _WORKER["bos_token_id"]
    eos_token_id: int = _WORKER["eos_token_id"]
    pad_token_id: int = _WORKER["pad_token_id"]
    normalize = _WORKER.get("normalize")
    grammar = TEN_M_PROFILE_SCHEMA.grammar

    texts: list[str] = []
    spans_per_row: list[list[tuple[int, int, int, int]]] = []
    orders: list[list[int]] = []
    for row in rows:
        source_index = int(row["_source_index"])
        order = field_permutation(
            keys,
            key_order=key_order,
            seed=key_order_seed,
            subset=subset,
            source_index=source_index,
        )
        try:
            if normalize is not None:
                row = normalize(row)
            # The grammar is named rather than inferred: a permutation of the
            # schema's keys matches no registered schema, and the fallback
            # would render the spaced v1 grammar instead of the pool's compact
            # v2. See the module docstring.
            text, spans = render_profile(
                row, [keys[field_id] for field_id in order], grammar=grammar
            )
        except ValueError as error:
            raise ValueError(
                f"Invalid pool profile {row.get(IDENTITY_COLUMN)!r}: {error}"
            ) from error
        # render_profile numbers fields by their position in the key order it
        # was given; store the canonical schema index instead.
        texts.append(text)
        spans_per_row.append(
            [
                (start, stop, role, order[field_id])
                for start, stop, role, field_id in spans
            ]
        )
        orders.append(order)

    field_fill = [0] * len(keys)
    for spans in spans_per_row:
        for _, _, role, field_id in spans:
            if role == PROFILE_TOKEN_ROLE_VALUE:
                field_fill[field_id] += 1

    tokenized = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)

    records: list[dict[str, Any]] = []
    for row, spans, order, values, offsets in zip(
        rows,
        spans_per_row,
        orders,
        tokenized["input_ids"],
        tokenized["offset_mapping"],
        strict=True,
    ):
        identity = str(row[IDENTITY_COLUMN])
        values = [int(value) for value in values]
        if len(values) != len(offsets):
            raise ValueError(f"Profile {identity} has misaligned token offsets")
        roles, field_ids = annotate_offsets(offsets, spans, source_index=identity)
        # BOS is the prompt a sample starts from and EOS is where it stops;
        # in SmolLM they are the same `<|endoftext|>` id.
        values = [bos_token_id, *values, eos_token_id]
        roles = [PROFILE_TOKEN_ROLE_OTHER, *roles, PROFILE_TOKEN_ROLE_OTHER]
        field_ids = [PROFILE_NO_FIELD_ID, *field_ids, PROFILE_NO_FIELD_ID]
        if any(value < 0 or value > UINT32_MAX for value in values):
            raise ValueError(f"Profile {identity} has a token outside uint32")
        # The loss masks padding by value, so a rendered token equal to the pad
        # id would silently drop out of supervision.
        if pad_token_id in values[1:-1]:
            raise ValueError(
                f"Profile {identity} renders the pad token {pad_token_id}"
            )
        records.append(
            {
                "source_index": int(row["_source_index"]),
                "source_id": identity,
                "length": len(values),
                "input_ids": values,
                "profile_token_roles": roles,
                "profile_field_ids": field_ids,
                "field_order": order,
            }
        )
    return chunk_index, records, field_fill


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def build_profile_lm_cache(
    *,
    cache_path: str | Path,
    source_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    key_order: str = KEY_ORDER_SHUFFLED,
    key_order_seed: int = DEFAULT_KEY_ORDER_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_records_per_subset: int | None = None,
    force: bool = False,
    build_command: str = BUILD_COMMAND,
) -> dict[str, Any]:
    """Build one profile-LM cache directory per subset and publish atomically."""
    schema = TEN_M_PROFILE_SCHEMA
    source_root = Path(source_root).resolve()
    workers = max(1, int(workers))
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if int(validation_size) < 0:
        raise ValueError("validation_size must be non-negative")
    if key_order not in KEY_ORDERS:
        raise ValueError(f"key_order must be one of {KEY_ORDERS}; got {key_order!r}")
    if max_records_per_subset is not None and int(max_records_per_subset) <= 0:
        raise ValueError("max_records_per_subset must be positive when provided")
    if not subsets:
        raise ValueError("at least one subset must be selected")

    # Fingerprint in the parent so the manifest records exactly what the
    # workers will load.
    tokenizer = load_profile_lm_tokenizer()
    common_manifest = {
        "complete": True,
        "schema_version": PROFILE_LM_CACHE_SCHEMA_VERSION,
        "algorithm": PROFILE_LM_CACHE_ALGORITHM,
        "build_command": build_command,
        "profile_schema": schema.name,
        "profile_keys": list(schema.keys),
        "profile_serialization": schema.serialization,
        "key_order": key_order,
        "key_order_seed": int(key_order_seed),
        "key_order_policy": KEY_ORDER_POLICIES[key_order],
        "input_layout": (
            "BOS, the rendered profile, EOS; labels are input_ids with -100 on "
            "padding only, so every profile token is supervised"
        ),
        "lm_repository": SMOLLM_REPOSITORY,
        "lm_revision": SMOLLM_REVISION,
        "lm_tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "lm_special_tokens": {
            "bos_token_id": int(tokenizer.bos_token_id),
            "eos_token_id": int(tokenizer.eos_token_id),
            "pad_token_id": int(tokenizer.pad_token_id),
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
            key_order=key_order,
            key_order_seed=int(key_order_seed),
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
        if (
            previous.get("profile_schema") == schema.name
            and previous.get("key_order") == key_order
        ):
            existing = dict(previous.get("subsets") or {})
    root_manifest = {
        **common_manifest,
        "subsets": {
            **existing,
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
    key_order: str,
    key_order_seed: int,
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

    arrow_schema = profile_lm_arrow_schema()
    worker_config = {
        "keys": keys,
        "subset": subset,
        "key_order": key_order,
        "key_order_seed": key_order_seed,
    }
    started = time.monotonic()
    token_total = 0
    field_fill = [0] * len(keys)
    counts = {"train": 0, "validation": 0}
    context = get_context("spawn")

    with atomic_cache_directory(destination, force=force) as staging:
        writers = {}
        sinks = {}
        try:
            for split in SPLITS:
                sink = pa.OSFile(str(staging / PROFILE_LM_DATA_FILENAMES[split]), "wb")
                sinks[split] = sink
                writers[split] = pa.ipc.new_stream(sink, arrow_schema)

            chunks = iter_source_chunks(
                shards, columns, chunk_size=chunk_size, limit=limit
            )
            bar = tqdm(
                total=total,
                desc=f"rendering {subset}",
                unit="profile",
                unit_scale=True,
                smoothing=0.05,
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
                            "Profile-LM results arrived out of order: expected "
                            f"chunk {expected_chunk}, got {chunk_index}"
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
                        token_total += record["length"]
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
                    _init_worker(worker_config)
                    consume(map(_render_chunk, chunks))
                else:
                    pool = context.Pool(
                        processes=workers,
                        initializer=_init_worker,
                        initargs=(worker_config,),
                    )
                    try:
                        consume(
                            bounded_imap(
                                pool, _render_chunk, chunks, window=workers * 2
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
            data_path = staging / PROFILE_LM_DATA_FILENAMES[split]
            if len(_ArrowRows(data_path)) != counts[split]:
                raise RuntimeError(
                    f"{subset}/{split}: Arrow row count changed after reopening"
                )
            split_metadata[split] = {
                "filename": PROFILE_LM_DATA_FILENAMES[split],
                "record_count": counts[split],
            }

        manifest = {
            **common_manifest,
            "subset": subset,
            "row_normalizer": row_normalizer_name(subset),
            "field_fill": {
                key: int(filled) for key, filled in zip(keys, field_fill, strict=True)
            },
            "tokens": {
                "total": int(token_total),
                "mean_per_profile": (
                    float(token_total) / written if written else 0.0
                ),
            },
            "source": {
                "root": str(source_root / subset),
                "record_count": total,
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
    empty = [key for key, filled in zip(keys, field_fill, strict=True) if not filled]
    if empty:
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
        f"{token_total / max(written, 1):.1f} SmolLM tokens/profile, "
        f"{token_total:,} tokens total, key_order={key_order} "
        f"-> {destination}",
        flush=True,
    )
    return manifest


class CachedProfileLMDataset(TorchDataset):
    """Read and validate one split of a profile-LM cache.

    ``__getitem__`` returns the plain causal-LM row --  ``input_ids`` and
    ``attention_mask`` -- next to the structural annotations.  The text
    collator keeps those under ``other_fields``; the generation eval reads them
    to index the memorization probe by field.
    """

    def __init__(
        self,
        args,
        cache_path: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase | None = None,
        num_samples: int | None = None,
        precompute_command: str = BUILD_COMMAND,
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
                "schema_version": PROFILE_LM_CACHE_SCHEMA_VERSION,
                "algorithm": PROFILE_LM_CACHE_ALGORITHM,
                "profile_schema": TEN_M_PROFILE_SCHEMA.name,
                "profile_keys": list(TEN_M_PROFILE_SCHEMA.keys),
                "profile_serialization": TEN_M_PROFILE_SCHEMA.serialization,
                "lm_repository": SMOLLM_REPOSITORY,
                "lm_revision": SMOLLM_REVISION,
            },
            fail=self._cache_error,
        )
        # Per subset, so it cannot live in the algorithm string without
        # invalidating the untouched subset's cache too.
        require_manifest_values(
            self.manifest,
            {"row_normalizer": row_normalizer_name(str(self.manifest.get("subset")))},
            fail=self._cache_error,
        )
        if tokenizer is not None and self.manifest.get(
            "lm_tokenizer_fingerprint"
        ) != tokenizer_fingerprint(tokenizer):
            self._cache_error("SmolLM tokenizer fingerprint does not match")

        split_manifest = self.manifest.get("splits", {}).get(split)
        if not isinstance(split_manifest, Mapping):
            self._cache_error(f"manifest has no {split!r} split")
        self._dataset = open_arrow_cache(
            self.cache_path / str(split_manifest.get("filename")),
            schema=profile_lm_arrow_schema(),
            expected_rows=split_manifest.get("record_count"),
            fail=self._cache_error,
            rows_class=_ArrowRows,
        )

        self._index = DatasetIndex.create(
            len(self._dataset),
            num_samples=num_samples,
            n_duplicates=kwargs.get("n_duplicates"),
        )
        lengths = self._dataset.column_values("length", stop=self._index.base_length)
        self._sequence_lengths = self._index.repeat([int(value) for value in lengths])

    def _cache_error(self, reason: str) -> None:
        raise RuntimeError(
            f"Profile-LM cache at {self.cache_path} is unavailable or stale: "
            f"{reason}. Build it with:\n  {self.precompute_command}"
        )

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return self._sequence_lengths

    @property
    def profile_keys(self) -> tuple[str, ...]:
        """Field vocabulary this split's field ids index into."""
        return tuple(self.manifest["profile_keys"])

    @property
    def key_order(self) -> str:
        return str(self.manifest.get("key_order", KEY_ORDER_SHUFFLED))

    @property
    def field_fill(self) -> dict[str, int]:
        """Rows of this subset that carried each field, as recorded at build."""
        recorded = self.manifest.get("field_fill")
        if not isinstance(recorded, Mapping):
            return {}
        return {str(key): int(value) for key, value in recorded.items()}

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
        input_ids = list(row["input_ids"])
        roles = list(row["profile_token_roles"])
        fields = list(row["profile_field_ids"])
        if not (len(input_ids) == len(roles) == len(fields) == row["length"]):
            self._cache_error(f"row {index} has misaligned profile annotations")
        return {
            "source_index": int(row["source_index"]),
            "source_id": str(row["source_id"]),
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "profile_token_roles": roles,
            "profile_field_ids": fields,
            "field_order": list(row["field_order"]),
        }


__all__ = [
    "BUILD_COMMAND",
    "DEFAULT_KEY_ORDER_SEED",
    "KEY_ORDERS",
    "KEY_ORDER_POLICIES",
    "KEY_ORDER_SCHEMA",
    "KEY_ORDER_SHUFFLED",
    "PROFILE_LM_CACHE_ALGORITHM",
    "PROFILE_LM_CACHE_SCHEMA_VERSION",
    "CachedProfileLMDataset",
    "build_profile_lm_cache",
    "field_permutation",
    "load_profile_lm_tokenizer",
    "profile_lm_arrow_schema",
]
