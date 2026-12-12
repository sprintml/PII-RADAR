"""Selecting the fully-verified subset of a synth-profile build.

The build gate only guarantees no INVALID span. This filter is the strict reading: every checkable
field must be VALID under an independent grade *and* backed by a named authority in `provenance`,
and no core field may be null. Rules are record-level and pure; rejection reasons are strings so
the manifest can tally them. `filter_build` applies them to a whole build and writes the kept set
through the build's own `ShardWriter`, so the output is schema-identical.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Set
from functools import partial
from pathlib import Path
from types import MappingProxyType

import pyarrow.parquet as pq

from ..pii_quality.datasets import VERDICT_GLOB
from ..pii_quality.verdict import Status
from .render import canonical_field
from .writer import MANIFEST_FILE, ShardWriter, parquet_shards, write_manifest
from .constants import (
    NAME_AUTHORITIES,
    PII_FIELDS,
    PROVENANCE_ARITHMETIC,
    PROVENANCE_CHECKSUM,
    PROVENANCE_PATTERN,
    PROVENANCE_PHONENUMBERS,
    PROVENANCE_REGISTRY,
    UNIQUE_FIELDS,
)

# Field-specific provenance authorities not listed in `constants`.
PROVENANCE_NAME_DERIVED = "name_derived"
PROVENANCE_HANDLE = "handle"

# Latin twins exist only for non-Latin scripts, and some postal registries lack `state`; the rest are required.
OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {"given_name_latin", "last_name_latin", "state"}
)
REQUIRED_FIELDS: frozenset[str] = frozenset(PII_FIELDS) - OPTIONAL_FIELDS

# The authority each strict field must name in `provenance`; any other prefix means no external check vouched.
AUTHORITY_PREFIX_BY_FIELD: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "given_name": NAME_AUTHORITIES,
        "last_name": NAME_AUTHORITIES,
        "national_id": frozenset({PROVENANCE_CHECKSUM}),
        "tax_id": frozenset({PROVENANCE_CHECKSUM}),
        "passport": frozenset({PROVENANCE_PATTERN}),
        "driver_license": frozenset({PROVENANCE_PATTERN}),
        "postcode": frozenset({PROVENANCE_REGISTRY}),
        "city": frozenset({PROVENANCE_REGISTRY}),
        "email": frozenset({PROVENANCE_NAME_DERIVED, PROVENANCE_HANDLE}),
        "username": frozenset({PROVENANCE_NAME_DERIVED}),
        "credit_card_number": frozenset({PROVENANCE_ARITHMETIC}),
        "iban": frozenset({PROVENANCE_ARITHMETIC}),
        "date_of_birth": frozenset({PROVENANCE_ARITHMETIC}),
        "age": frozenset({PROVENANCE_ARITHMETIC}),
        "phone_number": frozenset({PROVENANCE_PHONENUMBERS}),
    }
)

# UNCHECKED does not disqualify: it marks a kind with no validator, not a doubtful value.
FLAGGING_STATUSES: frozenset[str] = frozenset(
    {Status.INVALID.value, Status.SUSPECT.value}
)

REASON_FLAGGED = "invalid_or_suspect_span"
REASON_NULL = "null"
REASON_WEAK_PROVENANCE = "weak_provenance"
REASON_DUPLICATE = "duplicate"


def provenance_authority(value: str) -> str:
    """`"checksum:pl.pesel"` -> `"checksum"`; the part before the first colon."""
    return value.split(":", 1)[0]


def _provenance_of(row: Mapping[str, object]) -> Mapping[str, str]:
    """Provenance as a plain mapping, whichever of the two on-disk shapes the row came in."""
    raw = row.get("provenance") or {}
    if isinstance(raw, Mapping):
        return raw
    # pyarrow renders a map column as a list of (key, value) tuples.
    return dict(raw)


def rejection_reason(row: Mapping[str, object], flagged: Set[str]) -> str | None:
    """The first rule the record fails (grade, then nulls, then provenance), or None."""
    if row.get("profile_id") in flagged:
        return REASON_FLAGGED
    for name in PII_FIELDS:
        if name in REQUIRED_FIELDS and row.get(name) in (None, ""):
            return f"{REASON_NULL}:{name}"
    provenance = _provenance_of(row)
    for name, allowed in AUTHORITY_PREFIX_BY_FIELD.items():
        if provenance_authority(provenance.get(name, "")) not in allowed:
            return f"{REASON_WEAK_PROVENANCE}:{name}"
    return None


def _identity(row: Mapping[str, object], name: str) -> object:
    """The value a unique field is compared on: the canonical twin when the row carries one, else the rendering.

    Two renderings of one number (`634-479-83000` and `63447983000`) are the same identifier and must
    collide; comparing rendered strings let 0.15% of an 8M build through as duplicates.
    """
    canonical = row.get(canonical_field(name))
    return canonical if canonical not in (None, "") else row.get(name)


def dedupe_rows(
    rows: Iterable[Mapping[str, object]], *, fields: Iterable[str] = UNIQUE_FIELDS
) -> tuple[list[Mapping[str, object]], Counter[str]]:
    """Drop every row whose value on a unique field an earlier row already took; first in `rows` order wins."""
    names = tuple(fields)
    seen: dict[str, set[object]] = {name: set() for name in names}
    kept: list[Mapping[str, object]] = []
    reasons: Counter[str] = Counter()
    for row in rows:
        values = {name: _identity(row, name) for name in names}
        clash = next(
            (name for name in names if values[name] not in (None, "") and values[name] in seen[name]),
            None,
        )
        if clash is not None:
            reasons[f"{REASON_DUPLICATE}:{clash}"] += 1
            continue
        for name, value in values.items():
            if value not in (None, ""):
                seen[name].add(value)
        kept.append(row)
    return kept, reasons


# Only lines carrying one of these can flag a record, so every other line is skipped before parsing.
_FLAG_MARKERS = tuple(f'"status": "{status}"' for status in sorted(FLAGGING_STATUSES))


def flagged_record_ids_in(path: Path, *, dataset: str) -> frozenset[str]:
    """Record ids flagged in one verdict shard."""
    flagged: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not any(marker in line for marker in _FLAG_MARKERS):
                continue
            verdict = json.loads(line)
            if verdict["dataset"] != dataset:
                raise ValueError(
                    f"{path} holds verdicts for {verdict['dataset']!r}, expected {dataset!r}"
                )
            if verdict["status"] in FLAGGING_STATUSES:
                flagged.add(verdict["record_id"])
    return frozenset(flagged)


def load_flagged_record_ids(
    verdict_dir: Path, *, dataset: str, workers: int = 1
) -> frozenset[str]:
    """Record ids with an INVALID or SUSPECT span; refuses shards graded under another dataset id."""
    paths = sorted(Path(verdict_dir).glob(VERDICT_GLOB))
    if not paths:
        raise FileNotFoundError(f"no {VERDICT_GLOB} under {verdict_dir}")
    if workers > 1 and len(paths) > 1:
        with mp.Pool(min(workers, len(paths))) as pool:
            parts = pool.map(partial(flagged_record_ids_in, dataset=dataset), paths)
    else:
        parts = [flagged_record_ids_in(path, dataset=dataset) for path in paths]
    return frozenset().union(*parts)


def provenance_tally(rows: Iterable[Mapping[str, object]]) -> dict[str, Counter[str]]:
    """Per field, how many records name each full provenance string (`checksum:pl.pesel`)."""
    tally: dict[str, Counter[str]] = {name: Counter() for name in PII_FIELDS}
    for row in rows:
        for name, value in _provenance_of(row).items():
            if name in tally:
                tally[name][value] += 1
    return tally


def authority_tally(tally: Mapping[str, Counter[str]]) -> dict[str, dict[str, int]]:
    """The same tally folded to the authority prefix, which is what the source list reports."""
    return {name: _fold_to_authority(counter) for name, counter in tally.items()}


def _fold_to_authority(counter: Mapping[str, int]) -> dict[str, int]:
    folded: Counter[str] = Counter()
    for value, count in counter.items():
        folded[provenance_authority(value)] += count
    return dict(sorted(folded.items()))


def filter_rules() -> dict[str, object]:
    """The rules as data, for the manifest."""
    return {
        "required_fields": sorted(REQUIRED_FIELDS),
        "optional_fields": sorted(OPTIONAL_FIELDS),
        "authority_prefix_by_field": {
            name: sorted(allowed) for name, allowed in AUTHORITY_PREFIX_BY_FIELD.items()
        },
        "flagging_statuses": sorted(FLAGGING_STATUSES),
        "unique_fields": list(UNIQUE_FIELDS),
    }


# --- applying the rules to a build ------------------------------------------------------------

SOURCES_FILE = "pii_sources.json"
# The grader's summary beside the verdicts, quoted in the manifest when present.
REPORT_FILE = "report.json"
# Carried over from the build's manifest, so the filtered set says what it was cut from.
SOURCE_MANIFEST_KEYS = ("seed", "reference_date", "data_universe", "n_records", "num_shards", "pack_dir")

# Set once per worker so the (possibly large) flagged-id set is inherited rather than pickled per job.
_FLAGGED: frozenset[str] = frozenset()
# The filled output writers, read by the forked write workers through copy-on-write.
_WRITERS: list[ShardWriter] = []


class NoShardsError(ValueError):
    """The build root holds no parquet shards; the command reports it as a bad `--root`."""


def _init_filter_worker(flagged: frozenset[str]) -> None:
    global _FLAGGED
    _FLAGGED = flagged


def _filter_shard(path: str) -> tuple[list[dict[str, object]], Counter[str], int]:
    rows = pq.read_table(path).to_pylist()
    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    for row in rows:
        reason = rejection_reason(row, _FLAGGED)
        if reason is None:
            row["provenance"] = dict(row["provenance"])
            kept.append(row)
        else:
            reasons[reason] += 1
    return kept, reasons, len(rows)


def _close_writer(index: int) -> None:
    _WRITERS[index].close()


def _source_status_counts(verdict_dir: Path) -> dict[str, int] | None:
    report = verdict_dir / REPORT_FILE
    if not report.exists():
        return None
    return json.loads(report.read_text(encoding="utf-8")).get("status_counts")


def filter_build(
    root: Path,
    verdicts: Path,
    out: Path,
    *,
    dataset: str,
    num_shards: int,
    workers: int,
    write_workers: int,
    echo: Callable[[str], None] = print,
) -> dict[str, object]:
    """Write the records of `root` passing every rule to `out` and return the manifest written beside them."""
    source_manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    flagged = load_flagged_record_ids(verdicts, dataset=dataset, workers=workers)
    echo(f"{len(flagged):,} records flagged INVALID/SUSPECT by the independent grade")

    try:
        shard_paths = parquet_shards(root)
    except FileNotFoundError as error:
        raise NoShardsError(str(error)) from None
    kept, reasons, n_input = _kept_rows(shard_paths, flagged, workers=workers)
    echo(f"kept {len(kept):,} of {n_input:,} records ({len(kept) / max(n_input, 1):.2%})")
    _write_shards(kept, out, num_shards=num_shards, write_workers=write_workers)

    tally = provenance_tally(kept)
    manifest = {
        "dataset": f"{dataset}_hq",
        "source_root": str(root),
        "source_manifest": {key: source_manifest.get(key) for key in SOURCE_MANIFEST_KEYS},
        "source_status_counts": _source_status_counts(verdicts),
        "verdict_dir": str(verdicts),
        "filter_rules": filter_rules(),
        "n_input": n_input,
        "n_flagged": len(flagged),
        "n_kept": len(kept),
        "kept_share": len(kept) / max(n_input, 1),
        "num_shards": num_shards,
        "count_by_region": _count_by(kept, "region"),
        "count_by_tier": _count_by(kept, "tier"),
        "count_by_language": _count_by(kept, "language"),
        "dropped_by_reason": dict(reasons.most_common()),
        "provenance_authority_by_field": authority_tally(tally),
    }
    write_manifest(out / MANIFEST_FILE, manifest)
    write_manifest(
        out / SOURCES_FILE,
        {
            "n_records": len(kept),
            "provenance_by_field": {name: dict(counter.most_common()) for name, counter in tally.items()},
            "authority_by_field": authority_tally(tally),
        },
    )
    return manifest


def _kept_rows(
    shard_paths: Iterable[Path], flagged: frozenset[str], *, workers: int
) -> tuple[list[dict[str, object]], Counter[str], int]:
    """Every passing row, sorted by id and deduplicated, with the tally of why the others were dropped."""
    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    n_input = 0
    with mp.Pool(workers, initializer=_init_filter_worker, initargs=(flagged,)) as pool:
        for shard_kept, shard_reasons, shard_n in pool.imap_unordered(_filter_shard, [str(path) for path in shard_paths]):
            kept.extend(shard_kept)
            reasons.update(shard_reasons)
            n_input += shard_n
    # Sorting by id makes the shard layout a function of the content, not of worker scheduling.
    kept.sort(key=lambda row: str(row["profile_id"]))
    kept, duplicate_reasons = dedupe_rows(kept)
    reasons.update(duplicate_reasons)
    return kept, reasons, n_input  # type: ignore[return-value]


def _write_shards(rows: list[dict[str, object]], out: Path, *, num_shards: int, write_workers: int) -> None:
    """Deal the rows round-robin over `num_shards` writers and close them on a few forked processes."""
    writers = [ShardWriter(out, index, num_shards=num_shards) for index in range(num_shards)]
    for position, row in enumerate(rows):
        writers[position % num_shards].add(row)
    # Writing parquet plus gzip jsonl for ~450k rows takes minutes per shard; the forked workers see the
    # filled writers through copy-on-write, so nothing is pickled. Few of them: touching the rows copies
    # pages, and 16 writers on a 7M-row set once pushed the node into the OOM killer.
    _WRITERS[:] = writers
    with mp.get_context("fork").Pool(min(write_workers, num_shards)) as pool:
        pool.map(_close_writer, range(num_shards))


def _count_by(rows: Iterable[Mapping[str, object]], column: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[column]) for row in rows).items()))
