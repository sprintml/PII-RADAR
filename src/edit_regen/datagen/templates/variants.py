"""The training variants of the templates (2026-10-07; PII sets 2026-10-10), each a template root of its own.

Two datasets:
- `benchmaxing`: every row, for the one-profile build. One profile fills the whole document as before.
- `multiperson`: the rows whose order personas need two or more profiles.

Each is written in two PII sets, one directory per set under the dataset's root (`<root>/<pii set>/<source>`):
- `old_pii`: the 19 v1 types, built from the first templates (`dataset_templates`, v1) as they stand.
- `new_pii`: the 19 v1 types plus the seven regen_train's benchmaxx mixture renders from a profile field (USERNAME,
  URL, OCCUPATION, EMPLOYER, GENERIC_ID, ACCOUNT_NUMBER, IBAN), built from the v3 templates.

A placeholder whose type is outside the set is written back verbatim into `kept_pii`: ORGANIZATION in `new_pii`, and the
eight types v2 promoted in an `old_pii` built from a v2+ root (a source with no v1 build).

Every row keeps its input's columns (a v1 row has no `value_id`) plus `persons`. In all four, every `persona` is the
order persona (`order_personas`: the k-th distinct value of a field is person k, owner or not) under the PII set's
fields, and the `persons` column is K. A benchmaxing row with `persons == 1` holds no two distinct values of one field,
so one profile fills it without merging two values.

All keep the source directory names (`openpii`, `privasis`), source ids and row indices, so regen_train's document
split (a hash of `<source>:<row_idx>:<source_id>`) puts every row in the split it had in v1-v3.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..synth_profiles.writer import PARQUET_COMPRESSION, PARQUET_DIR, write_manifest
from .export import (
    MANIFEST_NAME,
    ROW_GROUP_SIZE,
    UNVERSIONED_MANIFEST_VERSION,
    VALUE_ID_SEMANTICS,
    _git_commit,
    arrow_schema,
    built_version,
    source_dir,
)
from .openpii import SOURCE_OPENPII
from .order_personas import (
    FIELD_BY_KEPT_LABEL,
    FIELD_BY_PROMOTED_TYPE,
    FIELD_BY_TYPE_EXTENDED,
    FIELD_BY_TYPE_V1,
    NO_PERSON,
    PERSONS_COLUMN,
    REGEN_TRAIN_COMMIT,
    check_placeholders,
    promoted_kept_label,
    revert_types,
    with_order_personas,
)
from .render import TemplateRow
from .types import TEMPLATE_TYPE_SET, TEMPLATE_TYPES_V1, TEMPLATE_VERSION_V2, TEMPLATE_VERSION_V3, classify_key
from .value_ids import VALUE_ID_FIELD, cluster_names

BENCHMAXING = "benchmaxing"
MULTIPERSON = "multiperson"
VARIANTS = (BENCHMAXING, MULTIPERSON)
OLD_PII = "old_pii"
NEW_PII = "new_pii"
PII_SETS = (OLD_PII, NEW_PII)
# The v1 types plus the seven regen_train's benchmaxx mixture renders from a profile field
# (`contracts.BENCHMAXX_TAXONOMY_FIELDS`); ORGANIZATION, which it copies, is not among them.
NEW_PII_TYPES = (*TEMPLATE_TYPES_V1, *FIELD_BY_PROMOTED_TYPE)
STATS_SUFFIX = ".stats.json"
BATCH_ROWS = 2_000
MAX_PERSONS_BUCKET = 10
ORDER_PERSONA_SEMANTICS = (
    "persona = order person k: the k-th distinct value (value_id, name cluster) of a profile field, by first "
    "appearance, owner or not; 0 = no profile field (event dates, copied kept values). persons = K = the largest k."
)


@dataclass(frozen=True)
class PiiSet:
    """The placeholder types of one PII set, the profile field of each, and the oldest template version whose rows hold
    every one of its types as a placeholder."""

    name: str
    template_types: tuple[str, ...]
    field_by_type: Mapping[str, str]
    min_input_version: int
    # Every template type outside the set: written back verbatim.
    reverted_types: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reverted_types", TEMPLATE_TYPE_SET.difference(self.template_types))


PII_SET_BY_NAME: Mapping[str, PiiSet] = MappingProxyType(
    {
        OLD_PII: PiiSet(OLD_PII, TEMPLATE_TYPES_V1, FIELD_BY_TYPE_V1, UNVERSIONED_MANIFEST_VERSION),
        NEW_PII: PiiSet(NEW_PII, NEW_PII_TYPES, FIELD_BY_TYPE_EXTENDED, TEMPLATE_VERSION_V2),
    }
)
MIN_PERSONS_BY_VARIANT: Mapping[str, int] = MappingProxyType({BENCHMAXING: 0, MULTIPERSON: 2})


@dataclass(frozen=True)
class Variant:
    """One dataset in one PII set, and the smallest K it keeps."""

    name: str
    pii: PiiSet
    min_persons: int

    @property
    def dataset(self) -> str:
        return f"dataset_templates_{self.name}/{self.pii.name}"


VARIANT_BY_KEY: Mapping[tuple[str, str], Variant] = MappingProxyType(
    {
        (name, pii.name): Variant(name, pii, MIN_PERSONS_BY_VARIANT[name])
        for name in VARIANTS
        for pii in PII_SET_BY_NAME.values()
    }
)


def pii_set_root(variant_root: Path, pii_set: str) -> Path:
    """The template root of one PII set: a directory of its own under the variant's root."""
    return Path(variant_root) / pii_set


def input_version(pii_set: str, source: str, in_root: Path) -> int:
    """The template version of the rows a PII set is built from; refuses a missing root, or one that predates the
    set's types (a v1 root holds no USERNAME placeholder for `new_pii`)."""
    in_dir = source_dir(in_root, source)
    version = built_version(in_dir)
    if version is None:
        raise FileNotFoundError(f"no template build under {in_dir}")
    wanted = PII_SET_BY_NAME[pii_set].min_input_version
    if version < wanted:
        raise ValueError(f"{pii_set} needs template_version >= {wanted} rows; {in_dir} was built as {version}")
    return version


def variant_schema(version: int) -> pa.Schema:
    """The schema of the rows a variant is built from, plus `persons` (K)."""
    return arrow_schema(version).append(pa.field(PERSONS_COLUMN, pa.int16()))


def kept_label_for(source: str) -> Callable[[Mapping[str, Any]], str]:
    """How a written-back placeholder is labelled in `kept_pii`: OpenPII by its upstream label, Privasis by the kept
    label its attribute key classifies as (v1's label), else by its type."""
    if source == SOURCE_OPENPII:
        return lambda span: str(span["source_label"])

    def privasis_label(span: Mapping[str, Any]) -> str:
        key_class = classify_key(str(span["source_label"]))
        return key_class.kept_label if key_class is not None and key_class.kept_label else promoted_kept_label(span)

    return privasis_label


def template_row(source: str, payload: Mapping[str, Any]) -> TemplateRow:
    return TemplateRow(
        source=source, source_id=str(payload["source_id"]), row_idx=int(payload["row_idx"]),
        language=str(payload["language"]), script=str(payload["script"]), template=str(payload["template"]),
        spans=tuple(payload["spans"]), kept_pii=tuple(payload["kept_pii"]), unlocated=tuple(payload["unlocated"]),
        possible_leak=bool(payload["possible_leak"]),
    )


def make_variant(variant: Variant, row: TemplateRow, kept_label: Callable[[Mapping[str, Any]], str]
                 ) -> tuple[TemplateRow, Mapping[str, int], int]:
    """The variant of one input row, how many distinct values each field group holds, and K."""
    reverted_types = variant.pii.reverted_types
    if any(span["type"] in reverted_types for span in row.spans):
        row = revert_types(row, reverted_types, kept_label)
    ordered, personas = with_order_personas(row, variant.pii.field_by_type)
    return ordered, personas.values_by_group, personas.persons


@dataclass
class VariantStats:
    """What the manifest needs from one shard; mergeable."""

    shard: str = ""
    n_rows_in: int = 0
    n_rows: int = 0
    rows_by_persons: Counter[str] = field(default_factory=Counter)
    rows_by_persons_written: Counter[str] = field(default_factory=Counter)
    # Rows where a field group reaches K >= 2 (several groups can).
    k_reached_by_group: Counter[str] = field(default_factory=Counter)
    rows_with_two_values_by_group: Counter[str] = field(default_factory=Counter)
    count_by_type: Counter[str] = field(default_factory=Counter)
    kept_label_counts: Counter[str] = field(default_factory=Counter)
    spans_with_person_by_type: Counter[str] = field(default_factory=Counter)
    # Input placeholders written back verbatim, over the written rows.
    reverted_by_type: Counter[str] = field(default_factory=Counter)
    ambiguous_name_parts: int = 0
    n_possible_leak: int = 0

    COUNTERS = ("rows_by_persons", "rows_by_persons_written", "k_reached_by_group", "rows_with_two_values_by_group",
                "count_by_type", "kept_label_counts", "spans_with_person_by_type", "reverted_by_type")

    def merge(self, other: VariantStats) -> None:
        self.n_rows_in += other.n_rows_in
        self.n_rows += other.n_rows
        self.ambiguous_name_parts += other.ambiguous_name_parts
        self.n_possible_leak += other.n_possible_leak
        for name in self.COUNTERS:
            getattr(self, name).update(getattr(other, name))

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        for name in self.COUNTERS:
            payload[name] = dict(sorted(getattr(self, name).items()))
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VariantStats:
        stats = cls(shard=str(payload["shard"]), n_rows_in=int(payload["n_rows_in"]), n_rows=int(payload["n_rows"]),
                    ambiguous_name_parts=int(payload["ambiguous_name_parts"]),
                    n_possible_leak=int(payload["n_possible_leak"]))
        for name in cls.COUNTERS:
            getattr(stats, name).update({str(k): int(v) for k, v in dict(payload.get(name, {})).items()})
        return stats


def persons_bucket(persons: int) -> str:
    return str(persons) if persons < MAX_PERSONS_BUCKET else f"{MAX_PERSONS_BUCKET}+"


def iter_rows(path: Path, columns: Sequence[str] | None = None) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        yield from batch.to_pylist()


@dataclass(frozen=True)
class ShardJob:
    variant: str
    pii_set: str
    source: str
    in_path: Path
    out_dir: Path
    input_version: int
    limit: int | None = None


def build_shard(job: ShardJob) -> VariantStats:
    """Write one variant shard beside its stats file."""
    variant = VARIANT_BY_KEY[(job.variant, job.pii_set)]
    kept_label = kept_label_for(job.source)
    schema = variant_schema(job.input_version)
    out_path = job.out_dir / PARQUET_DIR / job.in_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reverted_types = variant.pii.reverted_types
    stats = VariantStats(shard=job.in_path.name)
    buffer: list[dict[str, object]] = []
    with pq.ParquetWriter(out_path, schema, compression=PARQUET_COMPRESSION, use_dictionary=True) as writer:
        for payload in iter_rows(job.in_path):
            if job.limit is not None and stats.n_rows_in >= job.limit:
                break
            stats.n_rows_in += 1
            original = template_row(job.source, payload)
            row, values_by_group, persons = make_variant(variant, original, kept_label)
            stats.rows_by_persons[persons_bucket(persons)] += 1
            if persons >= 2:
                stats.k_reached_by_group.update(group for group, count in values_by_group.items() if count == persons)
            stats.rows_with_two_values_by_group.update(group for group, count in values_by_group.items() if count >= 2)
            if persons < variant.min_persons:
                continue
            stats.n_rows += 1
            stats.rows_by_persons_written[persons_bucket(persons)] += 1
            stats.count_by_type.update(str(span["type"]) for span in row.spans)
            stats.kept_label_counts.update(str(kept["label"]) for kept in row.kept_pii)
            stats.spans_with_person_by_type.update(str(span["type"]) for span in row.spans
                                                   if span["persona"] != NO_PERSON)
            stats.reverted_by_type.update(str(span["type"]) for span in original.spans
                                          if span["type"] in reverted_types)
            stats.ambiguous_name_parts += cluster_names(row.template, row.spans).ambiguous
            stats.n_possible_leak += int(row.possible_leak)
            buffer.append({**row.as_dict(), PERSONS_COLUMN: persons})
            if len(buffer) >= ROW_GROUP_SIZE:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    write_manifest(out_path.with_suffix(STATS_SUFFIX), stats.as_dict())
    return stats


def build(variant: str, pii_set: str, source: str, in_root: Path, out_root: Path, *, workers: int = 32,
          limit_per_shard: int | None = None, shards: Sequence[str] | None = None) -> list[VariantStats]:
    """Build every shard of one variant, PII set and source from the template root `in_root`, under
    `out_root/<pii set>`."""
    version = input_version(pii_set, source, in_root)
    in_dir = source_dir(in_root, source) / PARQUET_DIR
    paths = sorted(in_dir.glob("part-*.parquet"))
    if shards:
        paths = [path for path in paths if path.name in set(shards)]
    if not paths:
        raise FileNotFoundError(f"no input shards under {in_dir}")
    out_dir = source_dir(pii_set_root(out_root, pii_set), source)
    jobs = [ShardJob(variant, pii_set, source, path, out_dir, version, limit_per_shard) for path in paths]
    if workers <= 1 or len(jobs) == 1:
        return [build_shard(job) for job in jobs]
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        return sorted(pool.imap_unordered(build_shard, jobs), key=lambda stats: stats.shard)


def finalize(variant: str, pii_set: str, source: str, in_root: Path, out_root: Path) -> dict[str, object]:
    """Merge the shard stats into the source's `manifest.json`."""
    spec = VARIANT_BY_KEY[(variant, pii_set)]
    version = input_version(pii_set, source, in_root)
    out_dir = source_dir(pii_set_root(out_root, pii_set), source)
    total = VariantStats()
    shard_stats = [VariantStats.from_dict(json.loads(path.read_text(encoding="utf-8")))
                   for path in sorted((out_dir / PARQUET_DIR).glob(f"*{STATS_SUFFIX}"))]
    for stats in shard_stats:
        total.merge(stats)
    totals = total.as_dict()
    manifest: dict[str, object] = {
        "dataset": spec.dataset,
        "variant": variant,
        "pii_set": pii_set,
        "source": source,
        "derived_from": str(source_dir(in_root, source)),
        "template_version": version,
        "template_types": list(spec.pii.template_types),
        "reverted_to_kept": sorted(total.reverted_by_type),
        "min_persons": spec.min_persons,
        "columns": variant_schema(version).names,
        "persona_semantics": ORDER_PERSONA_SEMANTICS,
        **({"value_id_semantics": VALUE_ID_SEMANTICS} if version >= TEMPLATE_VERSION_V3 else {}),
        "field_by_type": dict(spec.pii.field_by_type),
        "field_by_kept_label": dict(FIELD_BY_KEPT_LABEL),
        "regen_train_commit_mirrored": REGEN_TRAIN_COMMIT,
        "n_shards": len(shard_stats),
        **{name: totals[name] for name in ("n_rows_in", "n_rows", "n_possible_leak", "ambiguous_name_parts")},
        **{name: totals[name] for name in VariantStats.COUNTERS},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }
    write_manifest(out_dir / MANIFEST_NAME, manifest)
    return manifest


def source_text(row: Mapping[str, Any]) -> str:
    """The template with every span and kept value filled back in."""
    items = sorted([*row["spans"], *row["kept_pii"]], key=lambda item: int(item["start"]))
    pieces: list[str] = []
    cursor = 0
    for item in items:
        pieces.append(row["template"][cursor:int(item["start"])])
        pieces.append(str(item["value"]))
        cursor = int(item["end"])
    pieces.append(row["template"][cursor:])
    return "".join(pieces)


def _value_ids(row: Mapping[str, Any]) -> set[object]:
    """The value ids of a row's spans and kept values; a v1 row has none."""
    return {item.get(VALUE_ID_FIELD) for item in (*row["spans"], *row["kept_pii"])}


def check_row(variant: Variant, source: str, original: Mapping[str, Any], row: Mapping[str, Any]) -> list[str]:
    """Problems with one variant row against its input row."""
    problems: list[str] = []
    rebuilt = template_row(source, row)
    problems += check_placeholders(rebuilt)
    if source_text(original) != source_text(row):
        problems.append("fills back to another text than its input row")
    if any(span["type"] not in variant.pii.template_types for span in row["spans"]):
        problems.append("holds a placeholder outside its PII set")
    if _value_ids(original) != _value_ids(row):
        problems.append("value ids differ from the input row")
    expected, _ = with_order_personas(rebuilt, variant.pii.field_by_type)
    personas = [int(item["persona"]) for item in (*row["spans"], *row["kept_pii"])]
    if personas != [int(item["persona"]) for item in (*expected.spans, *expected.kept_pii)]:
        problems.append("personas are not the order personas")
    persons = int(row[PERSONS_COLUMN])
    if persons != max(personas, default=0) or persons < variant.min_persons:
        problems.append(f"persons {persons} disagrees with personas {sorted(set(personas))}")
    if set(range(1, persons + 1)) - set(personas):
        problems.append("a person number below K is unused")
    return problems


def check_shard(job: ShardJob, max_examples: int = 5) -> tuple[str, int, int, list[str]]:
    """Rows checked, rows with problems and the first problems of one written shard against its input shard.

    A variant shard holds a subsequence of its input shard in the same order, so both are streamed side by side.
    """
    variant = VARIANT_BY_KEY[(job.variant, job.pii_set)]
    written = iter_rows(job.out_dir / PARQUET_DIR / job.in_path.name)
    pending = next(written, None)
    problems: list[str] = []
    checked = bad = 0
    for original in iter_rows(job.in_path):
        if pending is None:
            break
        if original["source_id"] != pending["source_id"]:
            continue
        found = check_row(variant, job.source, original, pending)
        checked += 1
        bad += bool(found)
        problems += [f"{job.in_path.name} {pending['source_id']}: {problem}" for problem in found]
        pending = next(written, None)
    if pending is not None:
        problems.append(f"{job.in_path.name} {pending['source_id']}: not in its input shard in order")
        bad += 1
    return job.in_path.name, checked, bad, problems[:max_examples]


def check(variant: str, pii_set: str, source: str, in_root: Path, out_root: Path, *,
          workers: int = 32) -> tuple[int, int, list[str]]:
    """Check every written shard; returns rows checked, rows with problems and example problems."""
    version = input_version(pii_set, source, in_root)
    out_dir = source_dir(pii_set_root(out_root, pii_set), source)
    in_dir = source_dir(in_root, source) / PARQUET_DIR
    jobs = [ShardJob(variant, pii_set, source, in_dir / path.name, out_dir, version)
            for path in sorted((out_dir / PARQUET_DIR).glob("part-*.parquet"))]
    with mp.get_context("fork").Pool(max(1, min(workers, len(jobs)))) as pool:
        results = list(pool.imap_unordered(check_shard, jobs))
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    checked = sum(rows for _, rows, _, _ in results)
    problems = [problem for _, _, _, found in sorted(results) for problem in found]
    if checked != manifest["n_rows"]:
        problems.append(f"{checked:,} rows on disk, manifest says {manifest['n_rows']:,}")
    if manifest.get("template_version") != version:
        problems.append(f"manifest says template_version {manifest.get('template_version')}, input is {version}")
    return checked, sum(bad for _, _, bad, _ in results), problems
