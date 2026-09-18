"""Paired ModernBERT-input/Qwen-target cache over the 10.67M-profile pool.

The source text is read directly from parquet, so both tokenizers run on the
same rendered string in one pass: no intermediate cache and no decode round trip
over ten million rows.  ``source_id`` carries the pool's ``profile_id``;
``source`` is not serialized and not stored, because it is constant within a
subset and is implied by the subset directory.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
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
    QWEN_REPOSITORY,
    QWEN_REVISION,
)

from ..cache_utils import (
    ArrowRows as _ArrowRows,
    CACHE_MANIFEST_FILENAME,
    DatasetIndex,
    atomic_cache_directory,
    open_arrow_cache,
    read_cache_manifest,
    read_json,
    require_manifest_values,
    source_identity,
    tokenizer_fingerprint,
    validate_source_identity,
)
from ..contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_SCHEMA,
)
from .serialization import annotate_offsets, render_profile


POOL_CACHE_SCHEMA_VERSION = 1
POOL_CACHE_ALGORITHM = "10m-profiles-modernbert-qwen-pairs-v1"
POOL_CACHE_DATA_FILENAMES = {"train": "train.arrow", "validation": "validation.arrow"}
SPLITS = ("train", "validation")

DEFAULT_SOURCE_ROOT = "/storage4/scronion/dataset_training"
DEFAULT_SUBSETS = ("profiles", "mockaroo_profiles")
DEFAULT_VALIDATION_SIZE = 50_000
DEFAULT_SPLIT_SEED = 123
# The paired cache a build checks its profile draws against: two builds that
# split the pool differently would not share a validation split, and a
# document rendered from a profile the other split also renders from is a
# leak nothing downstream could detect.
DEFAULT_PROFILE_CACHE = (
    "data/10M_profiles/cache/"
    "10M_profiles_full_address_v1_modernbert_enc_qwen3_0.6B_dec_profile_reconstruction"
)
DEFAULT_CHUNK_SIZE = 4096
UINT32_MAX = 2**32 - 1

# The pool's profile_id column is the stable row identity; `source` is dropped
# from both the rendered text and the cache (see the module docstring).
IDENTITY_COLUMN = "profile_id"


def paired_arrow_schema() -> pa.Schema:
    """The on-disk row layout every paired-profile reader and writer shares."""
    return pa.schema(
        [
            pa.field("source_index", pa.uint32(), nullable=False),
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("qwen_length", pa.uint32(), nullable=False),
            pa.field("input_ids", pa.list_(pa.uint32()), nullable=False),
            pa.field("profile_token_roles", pa.list_(pa.uint8()), nullable=False),
            pa.field("profile_field_ids", pa.list_(pa.int8()), nullable=False),
            pa.field("encoder_length", pa.uint32(), nullable=False),
            pa.field("encoder_input_ids", pa.list_(pa.uint32()), nullable=False),
        ]
    )


# --------------------------------------------------------------------------
# Per-subset row normalization
# --------------------------------------------------------------------------

# The trailing parts a `profiles` address restates from the row's own
# columns. They are left in the profile -- the pool states the whole address
# and so does every rendering of it -- and cut off only when the street and
# the building number are read out of it (`address_body`).
ADDRESS_SUFFIX_FIELDS = ("postcode", "city", "country")
CITY_RESAMPLE_NORMALIZER = "city-population-weighted-v1"
# How many of a subset's drawn rows may state an address the parser cannot cut
# into a street and a number before the template build refuses its own output.
# Measured at 0 of 400,000 rows over both pool subsets, so anything above this
# means the source changed shape, not that a few rows are odd.
MAX_UNPARSEABLE_ADDRESS_SHARE = 0.001

# A secondary unit written in front of the street, which is what
# `synthesis.AnglophoneProfiles` puts there for one row in eight (`Flat 12B,
# 5 High St`). It belongs to neither part: a `<ADDRESS_STREET>` placeholder is
# never a unit and no corpus has a placeholder for one, so it is cut off before
# the number is found and put back only by `street_line`, which is what a
# composed `full_address` renders.
ADDRESS_UNIT_PREFIX = re.compile(
    r"(?i)^(?:flat|apt\.?|apartment|unit|suite|ste\.?|room|rm\.?)\s+\S+,\s*"
)
# A building number, as the three subsets write one: digits, possibly with a
# letter, a slash or a dash after them (`217`, `12A`, `12/14`, `115-117`).
ADDRESS_NUMBER = re.compile(r"^\d[\w./-]*$")
# How a street and its building number are written together, by the region the
# row states. `profiles` renders every locale as `street, number`, so without
# this a German row would keep saying `Lübsstraße, 115`; a region outside the
# table keeps the order its own `address` was written in, which is the only
# evidence the pool offers for the regions only `mockaroo_profiles` covers.
STREET_LINE_ORDERS: dict[str, str] = {
    **{region: "{number} {street}"
       for region in ("US", "GB", "IE", "CA", "AU", "BR", "FR")},
    **{region: "{street} {number}"
       for region in ("DE", "NL", "PL", "SE", "DK")},
    **{region: "{street}, {number}" for region in ("ES", "IT", "PT")},
}


class UnparseableAddress(ValueError):
    """A row states an address that is neither `street, number` nor `number street`.

    Raised rather than passed through: a build that silently rendered the
    whole address where a bare street was asked for would teach the gate that a
    street carries a postcode. The build counts these per subset
    (`statistics.unparseable_address_<subset>`) and refuses above
    :data:`MAX_UNPARSEABLE_ADDRESS_SHARE`.
    """


@dataclass(frozen=True)
class AddressParts:
    """One row's ``address`` cut into the parts a placeholder can ask for.

    ``unit`` is the secondary designator and its separator, verbatim and
    including the trailing comma and space, or ``""``. ``order`` is the join
    the row itself was written with, used where :data:`STREET_LINE_ORDERS` does
    not name the region.
    """

    unit: str
    building_number: str
    street: str
    order: str


def address_body(row: Mapping[str, Any]) -> str:
    """The row's ``address`` without the parts it restates from its own columns.

    The ``profiles`` subset writes every address as ``street, number, postcode,
    city, country``, where the last three parts are the row's own ``postcode``,
    ``city`` and ``country`` verbatim (checked over all 7,161,502 rows: no
    exception). The profile keeps that whole string -- it is what the pool
    states, so it is what a rendered profile shows and what a document may be
    asked to reproduce -- and only the readers that want a street or a building
    number cut the suffix off, which is what this does.

    The suffix is matched against the row's fields rather than split on commas:
    one country name ("Netherlands, Kingdom Of The") contains a comma itself.
    An address that does not carry it is returned unchanged, which is both the
    ``number street`` the mockaroo and generated rows write and the honest
    answer for a row whose columns disagree with its address.
    """
    address = str(row.get("address") or "")
    parts = [
        "" if row.get(field) is None else str(row[field])
        for field in ADDRESS_SUFFIX_FIELDS
    ]
    if not any(parts):
        return address
    suffix = ", " + ", ".join(parts)
    if address.endswith(suffix) and len(address) > len(suffix):
        return address[: -len(suffix)]
    return address


def parse_address(row: Mapping[str, Any]) -> AddressParts:
    """Cut a row's ``address`` into its unit, building number and street.

    The three subsets write two forms between them -- ``street, number`` for
    ``profiles``, behind the ``postcode, city, country`` the row also states in
    its own columns, and ``number street`` for ``mockaroo_profiles`` and the
    generated anglophone rows, the latter behind an occasional unit.

    The restated suffix is cut first (:func:`address_body`), before either
    layout is tried, and that order is what makes the full form safe to read: a
    street beginning with a digit (`3 Maja` in Polish) would otherwise match the
    space form against the whole address and yield building number `3` with the
    postcode, city and country swept into the street. With the suffix gone the
    comma form matches first, which is why it is tried first at all -- a
    building number is never a whole comma-separated tail of several words.
    """
    address = str(row.get("address") or "")
    if not address:
        raise UnparseableAddress("row states no address")
    unit = ""
    body = address_body(row)
    match = ADDRESS_UNIT_PREFIX.match(body)
    if match is not None:
        unit, body = body[: match.end()], body[match.end():]
    street, separator, number = body.rpartition(", ")
    if separator and street and ADDRESS_NUMBER.match(number):
        return AddressParts(unit, number, street, "{street}, {number}")
    number, separator, street = body.partition(" ")
    if separator and street and ADDRESS_NUMBER.match(number):
        return AddressParts(unit, number, street, "{number} {street}")
    raise UnparseableAddress(
        f"address {address!r} is neither `street, number` nor `number street`"
    )


def split_address(row: Mapping[str, Any]) -> tuple[str, str]:
    """The row's building number and street, without any secondary unit."""
    parts = parse_address(row)
    return parts.building_number, parts.street


def street_line(row: Mapping[str, Any]) -> str:
    """The row's street and building number written together, region-correctly.

    The unit prefix is put back in front, so a composed ``full_address`` still
    shows the ``Flat 12B,`` a bare ``<ADDRESS_STREET>`` drops.
    """
    parts = parse_address(row)
    order = STREET_LINE_ORDERS.get(str(row.get("region") or "").upper(), parts.order)
    return parts.unit + order.format(number=parts.building_number, street=parts.street)


# Which subsets are rewritten before rendering, by the name the cache manifest
# records under ``row_normalizer``. The reader checks that name, so a cache
# built before a normalizer existed (or with a different one) is refused as
# stale for that subset only; the other subset's cache stays loadable.
def _resample_city(row: Mapping[str, Any]) -> dict[str, Any]:
    # Imported per call rather than at module scope: `synthesis` reads this
    # module's normalizer names, pruning helper and registry, so importing it
    # from here at import time would make the two modules import each other.
    # `sys.modules` caches it, so this costs a dictionary lookup per row.
    from .synthesis import resample_profile_city

    return resample_profile_city(row)


ROW_NORMALIZERS: dict[str, tuple[str, Callable[[Mapping[str, Any]], dict[str, Any]]]] = {
    "profiles": (CITY_RESAMPLE_NORMALIZER, _resample_city),
    "mockaroo_profiles": (CITY_RESAMPLE_NORMALIZER, _resample_city),
    # Generated rather than read off disk, and so never cached by this module,
    # but the render-time chain falls back to this registry (see
    # `synthesis.render_row_normalizer`) and the generated rows need the same
    # gazetteer cities the pool rows get.
    "anglophone_profiles": (CITY_RESAMPLE_NORMALIZER, _resample_city),
}


def row_normalizer_name(subset: str) -> str | None:
    entry = ROW_NORMALIZERS.get(subset)
    return None if entry is None else entry[0]


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(keys: tuple[str, ...], subset: str | None = None) -> None:
    """Load one tokenizer pair per worker process."""
    entry = ROW_NORMALIZERS.get(subset) if subset is not None else None
    _WORKER["normalize"] = None if entry is None else entry[1]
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
    encoder: PreTrainedTokenizerBase = _WORKER["encoder"]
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
    return chunk_index, records, field_fill


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def subset_shards(source_root: Path, subset: str) -> list[Path]:
    shards = sorted((source_root / subset / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(
            f"No parquet shards under {source_root / subset / 'parquet'}"
        )
    return shards


def shard_row_counts(shards: Sequence[Path]) -> list[int]:
    """Read row counts from the parquet footers without touching the data."""
    return [pq.ParquetFile(path).metadata.num_rows for path in shards]


def shard_missing_columns(
    shards: Sequence[Path], columns: Sequence[str]
) -> dict[str, list[str]]:
    """Map each shard that lacks requested columns to the ones it is missing.

    Read from the parquet footers, so this costs one metadata read per shard.
    """
    missing: dict[str, list[str]] = {}
    for path in shards:
        available = set(pq.ParquetFile(path).schema_arrow.names)
        absent = [name for name in columns if name not in available]
        if absent:
            missing[str(path)] = absent
    return missing


def require_source_columns(shards: Sequence[Path], columns: Sequence[str]) -> None:
    """Refuse to build unless every shard carries every serialized column.

    ``ParquetFile.iter_batches(columns=...)`` drops names that the file does
    not have instead of raising, and :func:`render_profile` then skips the
    field as if it were null. Together they turn a column that disappeared
    upstream into a cache whose layout counts are silently zero for that field
    -- so check the footers before spending hours tokenizing.
    """
    missing = shard_missing_columns(shards, columns)
    if not missing:
        return
    # A view that stopped exporting a column drops it from every shard, so
    # group by the set of absent names instead of naming all sixteen.
    grouped: dict[tuple[str, ...], list[str]] = {}
    for path, absent in sorted(missing.items()):
        grouped.setdefault(tuple(absent), []).append(Path(path).name)
    detail = "; ".join(
        f"{', '.join(absent)} absent from {len(names)} of {len(shards)} shards "
        f"(e.g. {names[0]})"
        for absent, names in grouped.items()
    )
    raise ValueError(
        f"Source parquet is missing serialized profile fields: {detail}. "
        "Check the source manifest's `dropped_columns` -- the pool view may "
        "have stopped exporting these fields. Restore them upstream, or drop "
        "them from the profile schema and lower model.ddim.layout_fields to "
        "match; building anyway would cache them as permanently empty."
    )


def iter_source_chunks(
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


def validation_flags(total: int, validation_size: int, split_seed: int) -> np.ndarray:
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


def bounded_imap(pool, function, iterable, *, window: int):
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


# --------------------------------------------------------------------------
# Random-access views over the pool, for the builds that pair its rows
# --------------------------------------------------------------------------


def materialize_pool(source_root: Path, subsets: Sequence[str], destination: Path,
                     keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Copy each subset's parquet into one memory-mappable Arrow stream.

    Random row access is what a pairing build needs and what parquet cannot
    give; an IPC file is shared read-only by every worker through the page
    cache.
    """
    columns = [IDENTITY_COLUMN, *keys]
    materialized = {}
    for subset in subsets:
        shards = subset_shards(source_root, subset)
        require_source_columns(shards, columns)
        table = pq.read_table([str(path) for path in shards], columns=columns)
        path = destination / f"{subset}.arrow"
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        materialized[subset] = {
            "path": path,
            "record_count": table.num_rows,
            "shards": [source_identity(shard, include_hash=True) for shard in shards],
        }
    return materialized


class ProfilePool:
    """Uniform draws from one split of the materialized pool and its generated rows.

    ``generated`` subsets (:class:`~.synthesis.AnglophoneProfiles`) are read
    like the materialized ones -- a row count and a row per ordinal -- and are
    split train/validation the same way, so a document never renders from a
    profile the other split also renders from. A draw is uniform over every row
    of every subset, so a generated subset's size is its share of the pool.
    """

    def __init__(self, paths: Mapping[str, Path], *, validation_size: int, split_seed: int,
                 generated: Mapping[str, Any] | None = None):
        # Imported per call rather than at module scope: `synthesis` reads this
        # module's normalizer names and registry, so importing it from here at
        # import time would make the two modules import each other.
        from .synthesis import render_row_normalizer

        self._rows: dict[str, Any] = {subset: _ArrowRows(path)
                                      for subset, path in sorted(paths.items())}
        self._rows.update(sorted((generated or {}).items()))
        self._ordinals: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
        for subset, rows in self._rows.items():
            held_out = validation_flags(len(rows), validation_size, split_seed)
            self._ordinals["validation"][subset] = held_out.nonzero()[0]
            self._ordinals["train"][subset] = (~held_out).nonzero()[0]
        self._normalizers = {subset: render_row_normalizer(subset)[1] for subset in self._rows}
        # Address draws and the ones the parser could not cut, per subset. A
        # caller drains this into its own statistics, so a build can refuse a
        # source whose addresses stopped having the shape `split_address` reads
        # without walking the pool twice.
        self.counts: Counter = Counter()

    def row(self, subset: str, ordinal: int) -> tuple[str, dict[str, Any]]:
        row = self._rows[subset][int(ordinal)]
        normalize = self._normalizers[subset]
        if normalize is not None:
            row = normalize(row)
        return f"{subset}:{row[IDENTITY_COLUMN]}", row

    def split_size(self, split: str) -> int:
        """How many profiles the split holds over every subset."""
        return sum(len(ordinals) for ordinals in self._ordinals[split].values())

    def nth(self, split: str, index: int) -> tuple[str, dict[str, Any]]:
        """The ``index``-th profile of the split, subsets in name order.

        Enumerating ``range(split_size(split))`` visits every profile of the
        split exactly once, which is what a caller drawing *without*
        replacement needs and :meth:`sample` cannot give.
        """
        remaining = int(index)
        if remaining < 0:
            raise IndexError(index)
        for subset, ordinals in self._ordinals[split].items():
            if remaining < len(ordinals):
                return self.row(subset, ordinals[remaining])
            remaining -= len(ordinals)
        raise IndexError(
            f"index {int(index)} outside the {self.split_size(split)} {split} profiles"
        )

    def sample(self, rng: random.Random, split: str, required: Sequence[str], *,
               exclude: str | Collection[str] | None = None,
               match: Callable[[Mapping[str, Any]], bool] | None = None,
               attempts: int = 1000) -> tuple[str, dict[str, Any]]:
        """Draw a profile stating every required field, distinct from ``exclude``.

        ``exclude`` is one identity or a collection of them. ``match`` is an
        extra condition on the row itself, which a caller needs when the
        condition is not "states this field".
        """
        excluded = frozenset(
            () if exclude is None else ((exclude,) if isinstance(exclude, str) else exclude)
        )
        subsets = list(self._ordinals[split])
        sizes = [len(self._ordinals[split][subset]) for subset in subsets]
        total = sum(sizes)
        for _ in range(attempts):
            draw = rng.randrange(total)
            for subset, size in zip(subsets, sizes, strict=True):
                if draw < size:
                    break
                draw -= size
            identity, row = self.row(subset, self._ordinals[split][subset][draw])
            if identity in excluded:
                continue
            if any(row.get(field) in (None, "") for field in required):
                continue
            # Every address part -- a bare street, a building number, and every
            # composed layout -- is cut out of `address`, so a row whose address
            # will not cut is not usable wherever one is required, and is
            # redrawn rather than rendered whole (`UnparseableAddress`).
            if "address" in required:
                self.counts[f"address_draws_{subset}"] += 1
                try:
                    parse_address(row)
                except UnparseableAddress:
                    self.counts[f"unparseable_address_{subset}"] += 1
                    continue
            if match is not None and not match(row):
                continue
            return identity, row
        constraint = (f" matching {getattr(match, 'description', 'the caller')}"
                      if match is not None else "")
        raise RuntimeError(
            f"No {split} profile with {sorted(required)}{constraint} in {attempts} draws"
        )


def require_profile_cache(profile_cache: Path | None, subsets: Sequence[str]) -> None:
    """Refuse a paired cache that is not on disk, before anything is read.

    :func:`profile_cache_manifests` cannot run until the pool has been
    materialized, because it compares record counts, and materializing is
    minutes of reading. This is the same existence check with nothing behind
    it, so a builder can make it as a precondition and fail in a second.
    """
    if profile_cache is None:
        return
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} does not exist, so this build cannot check that the "
                f"{subset} rows it draws are split the same way as {profile_cache}. "
                "Build that cache first, name another one, or pass an empty "
                "--profile-cache to state that this build is paired with none."
            )


def profile_cache_manifests(profile_cache: Path | None, subsets: Sequence[str], *,
                            validation_size: int, split_seed: int,
                            record_counts: Mapping[str, int]) -> dict[str, Any]:
    """Record, and check against, the paired cache the profiles are split like.

    The check is what keeps a document from being rendered with a profile the
    paired cache holds out, so a build either makes it or says it is not paired
    with a cache -- ``None``, which the CLIs spell ``--profile-cache ''``. A
    cache that was named and is not on disk raises. It used to be skipped, which
    left `profiles.cache_manifests` empty and said nothing, so a build that
    never ran the check was indistinguishable in its own manifest from one that
    passed it -- and a typo, or a default naming a cache that has not been
    rebuilt yet, silently disabled the guard.
    """
    recorded: dict[str, Any] = {}
    if profile_cache is None:
        return recorded
    require_profile_cache(profile_cache, subsets)
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        manifest = read_json(path, description=str(path))
        expected = {"validation_size": validation_size, "split_seed": split_seed}
        actual = {key: manifest.get(key) for key in expected}
        if (actual != expected
                or manifest.get("source", {}).get("record_count") != record_counts[subset]):
            raise ValueError(
                f"{path} splits the pool with {actual} over "
                f"{manifest.get('source', {}).get('record_count')} rows; this build uses "
                f"{expected} over {record_counts[subset]}. The two would not share "
                "a validation split."
            )
        recorded[subset] = source_identity(path, include_hash=True)
    return recorded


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
        # The schema's own grammar, not the module default: the 10M pool
        # renders the compact `plain-key-value-v2`, and a cache built under one
        # grammar must never load as the other.
        "profile_serialization": schema.serialization,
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
    workers: int,
    chunk_size: int,
    limit: int | None,
    force: bool,
    common_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    shards = subset_shards(source_root, subset)
    require_source_columns(shards, columns)
    shard_rows = shard_row_counts(shards)
    total = sum(shard_rows)
    if limit is not None:
        total = min(total, limit)
    held_out = validation_flags(total, validation_size, split_seed)

    arrow_schema = paired_arrow_schema()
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
                sink = pa.OSFile(str(staging / POOL_CACHE_DATA_FILENAMES[split]), "wb")
                sinks[split] = sink
                writers[split] = pa.ipc.new_stream(sink, arrow_schema)

            chunks = iter_source_chunks(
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
                if workers == 1:
                    _init_worker(keys, subset)
                    consume(map(_tokenize_rows, chunks))
                else:
                    pool = context.Pool(
                        processes=workers,
                        initializer=_init_worker,
                        initargs=(keys, subset),
                    )
                    try:
                        consume(
                            bounded_imap(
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
            "row_normalizer": row_normalizer_name(subset),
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
            "splits": split_metadata,
        }
        (staging / CACHE_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    elapsed = time.monotonic() - started
    empty = [key for key, filled in zip(keys, field_fill, strict=True) if not filled]
    if empty:
        # The column was there (require_source_columns passed) but held no
        # value in any row, so its layout-vector slot is dead weight.
        print(
            f"[{subset}] WARNING: no row carried a value for "
            f"{', '.join(empty)}; {len(empty)} of {len(keys)} layout counts "
            "are zero for every profile in this subset",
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
        try:
            missing = shard_missing_columns(readable, [IDENTITY_COLUMN, *keys])
        except (OSError, pa.ArrowException) as error:
            problems.append(f"source columns cannot be read ({error})")
        else:
            # One line per distinct set of dropped fields: a view that stopped
            # exporting a column drops it from all sixteen shards at once, and
            # sixteen identical lines only bury the other problems.
            grouped: dict[tuple[str, ...], list[str]] = {}
            for path, absent in sorted(missing.items()):
                grouped.setdefault(tuple(absent), []).append(Path(path).name)
            for absent, names in grouped.items():
                problems.append(
                    f"{len(names)} of {len(readable)} source shards no longer "
                    f"have the serialized field(s) {', '.join(absent)} "
                    f"(e.g. {names[0]}); rebuilding from them would cache "
                    "those fields as empty"
                )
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
                "profile_serialization": TEN_M_PROFILE_SCHEMA.serialization,
                "qwen_repository": QWEN_REPOSITORY,
                "qwen_revision": QWEN_REVISION,
                "encoder_repository": MODERNBERT_REPOSITORY,
                "encoder_revision": MODERNBERT_REVISION,
            },
            fail=self._cache_error,
        )
        # The normalizer is per subset, so it cannot live in the algorithm
        # string without invalidating the untouched subset's cache too.
        require_manifest_values(
            self.manifest,
            {"row_normalizer": row_normalizer_name(str(self.manifest.get("subset")))},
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

    @property
    def field_fill(self) -> dict[str, int]:
        """Rows of this subset that carried each field, as recorded at build.

        Empty for caches built before the build started recording it. A zero
        here means the field's layout-vector slot is constant across the whole
        subset, which is what a source that stopped exporting the column looks
        like from the reader's side.
        """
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
    "ADDRESS_UNIT_PREFIX",
    "AddressParts",
    "CITY_RESAMPLE_NORMALIZER",
    "CachedPooledProfileDataset",
    "DEFAULT_PROFILE_CACHE",
    "DEFAULT_SOURCE_ROOT",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_SUBSETS",
    "DEFAULT_VALIDATION_SIZE",
    "MAX_UNPARSEABLE_ADDRESS_SHARE",
    "POOL_CACHE_ALGORITHM",
    "ProfilePool",
    "ROW_NORMALIZERS",
    "STREET_LINE_ORDERS",
    "UnparseableAddress",
    "address_body",
    "bounded_imap",
    "build_pooled_profile_cache",
    "iter_source_chunks",
    "materialize_pool",
    "paired_arrow_schema",
    "parse_address",
    "profile_cache_manifests",
    "require_profile_cache",
    "require_source_columns",
    "row_normalizer_name",
    "shard_missing_columns",
    "shard_row_counts",
    "split_address",
    "street_line",
    "subset_shards",
    "validation_flags",
    "verify_pool_sources",
]
