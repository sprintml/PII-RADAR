"""The training variant of the templates (2026-10-07; PII sets 2026-10-10), a template root of its own.

One dataset, `multiperson`: the rows whose order personas need two or more profiles. It is written in two PII sets,
one directory per set under the dataset's root (`<root>/<pii set>/<source>`):
- `old_pii`: the 19 v1 types, built from the first templates (`dataset_templates`, v1) as they stand.
- `new_pii`: the 19 v1 types plus seven that render from a profile field of the v2 training view (USERNAME, URL,
  OCCUPATION, EMPLOYER, GENERIC_ID, ACCOUNT_NUMBER, IBAN), built from the v3 templates.

A placeholder whose type is outside the set is written back verbatim into `kept_pii`: ORGANIZATION in `new_pii`, and the
eight types v2 promoted in an `old_pii` built from a v2+ root (a source with no v1 build). Every row keeps its input's
columns (a v1 row has no `value_id`) plus `persons`; every `persona` is the order persona (`order_personas`) under the
PII set's fields, and `persons` is K. Source directory names, source ids and row indices are kept, so radar_train's
document split (a hash of `<source>:<row_idx>:<source_id>`) puts every row in the split it had in v1-v3.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pyarrow as pa

from ..synth_profiles.writer import PARQUET_DIR, write_manifest
from .dataset import (MANIFEST_NAME, STATS_SUFFIX, UNVERSIONED_MANIFEST_VERSION, ShardTallies, ShardWriter,
                      arrow_schema, built_version, fill_values, git_commit, iter_rows, read_json, run_shards,
                      shard_paths, source_dir, stats_paths)
from .openpii import SOURCE_OPENPII
from .order_personas import (FIELD_BY_KEPT_LABEL, FIELD_BY_PROMOTED_TYPE, FIELD_BY_TYPE_EXTENDED, FIELD_BY_TYPE_V1,
                             NO_PERSON, PERSONS_COLUMN, RADAR_TRAIN_COMMIT, with_order_personas)
from .privasis_keys import classify_key
from .render import TemplateRow
from .types import (EMPLOYER, KEPT_ORGANIZATION, TEMPLATE_TYPE_SET, TEMPLATE_TYPES_V1, TEMPLATE_VERSION_V2,
                    TEMPLATE_VERSION_V3, placeholder)
from .value_ids import VALUE_ID_FIELD, VALUE_ID_SEMANTICS, cluster_names

MULTIPERSON = "multiperson"
VARIANTS = (MULTIPERSON,)
MIN_PERSONS_BY_VARIANT: Mapping[str, int] = MappingProxyType({MULTIPERSON: 2})
OLD_PII = "old_pii"
NEW_PII = "new_pii"
PII_SETS = (OLD_PII, NEW_PII)
SHARD_PATTERN = "part-*.parquet"
MAX_PERSONS_BUCKET = 10
ORDER_PERSONA_SEMANTICS = (
    "persona = order person k: the k-th distinct value (value_id, name cluster) of a profile field, by first "
    "appearance, owner or not; 0 = no profile field (event dates, copied kept values). persons = K = the largest k."
)


@dataclass(frozen=True)
class PiiSet:
    """The placeholder types of one PII set, the profile field of each, and the oldest template version whose rows hold
    every one of its types as a placeholder."""

    template_types: tuple[str, ...]
    field_by_type: Mapping[str, str]
    min_input_version: int

    @property
    def reverted_types(self) -> frozenset[str]:
        """Every template type outside the set: written back verbatim."""
        return TEMPLATE_TYPE_SET.difference(self.template_types)


PII_SET_BY_NAME: Mapping[str, PiiSet] = MappingProxyType({
    OLD_PII: PiiSet(TEMPLATE_TYPES_V1, FIELD_BY_TYPE_V1, UNVERSIONED_MANIFEST_VERSION),
    # ORGANIZATION, which is copied, is not among the new types.
    NEW_PII: PiiSet((*TEMPLATE_TYPES_V1, *FIELD_BY_PROMOTED_TYPE), FIELD_BY_TYPE_EXTENDED, TEMPLATE_VERSION_V2),
})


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
    """How a written-back placeholder is labeled in `kept_pii`: OpenPII by its upstream label, Privasis by the kept
    label its attribute key classifies as (v1's label), else as v1 kept it: EMPLOYER was ORGANIZATION, the other
    promoted types share their kept label's name."""
    if source == SOURCE_OPENPII:
        return lambda span: str(span["source_label"])

    def privasis_label(span: Mapping[str, Any]) -> str:
        key_class = classify_key(str(span["source_label"]))
        if key_class is not None and key_class.kept_label:
            return key_class.kept_label
        return KEPT_ORGANIZATION if span["type"] == EMPLOYER else str(span["type"])

    return privasis_label


def template_row(source: str, payload: Mapping[str, Any]) -> TemplateRow:
    return TemplateRow(
        source, str(payload["source_id"]), int(payload["row_idx"]), str(payload["language"]), str(payload["script"]),
        str(payload["template"]), tuple(payload["spans"]), tuple(payload["kept_pii"]), tuple(payload["unlocated"]),
        bool(payload["possible_leak"]),
    )


def revert_types(row: TemplateRow, types: frozenset[str],
                 kept_label: Callable[[Mapping[str, Any]], str]) -> TemplateRow:
    """The row with every placeholder of `types` written back verbatim and listed in `kept_pii` under `kept_label`,
    as the v1 build kept those values; all other offsets shift by the length difference."""
    items = sorted([(int(span["start"]), 0, span) for span in row.spans]
                   + [(int(kept["start"]), 1, kept) for kept in row.kept_pii], key=lambda item: item[:2])
    pieces: list[str] = []
    spans: list[dict[str, object]] = []
    kept_pii: list[dict[str, object]] = []
    cursor = shift = 0
    for start, is_kept, item in items:
        end = int(item["end"])
        pieces.append(row.template[cursor:start])
        if not is_kept and item["type"] in types:
            value = str(item["value"])
            pieces.append(value)
            rest = {name: item[name] for name in item if name not in ("start", "end", "type", "source_label", "value")}
            kept_pii.append({"start": start + shift, "end": start + shift + len(value), "label": kept_label(item),
                             "value": value, **rest})
            shift += len(value) - (end - start)
        else:
            pieces.append(row.template[start:end])
            (kept_pii if is_kept else spans).append({**item, "start": start + shift, "end": end + shift})
        cursor = end
    pieces.append(row.template[cursor:])
    return replace(row, template="".join(pieces), spans=tuple(spans), kept_pii=tuple(kept_pii))


def make_variant(pii: PiiSet, row: TemplateRow, kept_label: Callable[[Mapping[str, Any]], str]
                 ) -> tuple[TemplateRow, Mapping[str, int], int]:
    """The variant of one input row, how many distinct values each field group holds, and K."""
    if any(span["type"] in pii.reverted_types for span in row.spans):
        row = revert_types(row, pii.reverted_types, kept_label)
    ordered, values_by_group = with_order_personas(row, pii.field_by_type)
    return ordered, values_by_group, max(values_by_group.values(), default=0)


def persons_bucket(persons: int) -> str:
    return str(persons) if persons < MAX_PERSONS_BUCKET else f"{MAX_PERSONS_BUCKET}+"


@dataclass
class VariantStats(ShardTallies):
    """What the manifest needs from one shard; mergeable."""

    KEYS: ClassVar[tuple[str, ...]] = ("shard",)
    OPTIONAL: ClassVar[frozenset[str]] = frozenset({
        "rows_by_persons", "rows_by_persons_written", "k_reached_by_group", "rows_with_two_values_by_group",
        "count_by_type", "kept_label_counts", "spans_with_person_by_type", "reverted_by_type",
    })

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

    def add_row(self, pii: PiiSet, min_persons: int, original: TemplateRow, row: TemplateRow,
                values_by_group: Mapping[str, int], persons: int) -> bool:
        """Tally one input row and its variant row; whether the variant keeps it (K reaches `min_persons`)."""
        self.n_rows_in += 1
        self.rows_by_persons[persons_bucket(persons)] += 1
        if persons >= 2:
            self.k_reached_by_group.update(group for group, count in values_by_group.items() if count == persons)
        self.rows_with_two_values_by_group.update(group for group, count in values_by_group.items() if count >= 2)
        if persons < min_persons:
            return False
        self.n_rows += 1
        self.rows_by_persons_written[persons_bucket(persons)] += 1
        self.count_by_type.update(str(span["type"]) for span in row.spans)
        self.kept_label_counts.update(str(kept["label"]) for kept in row.kept_pii)
        self.spans_with_person_by_type.update(str(span["type"]) for span in row.spans if span["persona"] != NO_PERSON)
        self.reverted_by_type.update(str(span["type"]) for span in original.spans if span["type"] in pii.reverted_types)
        self.ambiguous_name_parts += cluster_names(row.template, row.spans).ambiguous
        self.n_possible_leak += int(row.possible_leak)
        return True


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
    pii = PII_SET_BY_NAME[job.pii_set]
    kept_label = kept_label_for(job.source)
    stats = VariantStats(shard=job.in_path.name)
    with ShardWriter(job.out_dir, job.in_path.stem, variant_schema(job.input_version), jsonl=False) as writer:
        for payload in iter_rows(job.in_path):
            if job.limit is not None and stats.n_rows_in >= job.limit:
                break
            original = template_row(job.source, payload)
            row, values_by_group, persons = make_variant(pii, original, kept_label)
            if stats.add_row(pii, MIN_PERSONS_BY_VARIANT[job.variant], original, row, values_by_group, persons):
                writer.write({**row.as_dict(), PERSONS_COLUMN: persons})
    write_manifest(job.out_dir / PARQUET_DIR / f"{job.in_path.stem}{STATS_SUFFIX}", stats.as_dict())
    return stats


def build(variant: str, pii_set: str, source: str, in_root: Path, out_root: Path, *, workers: int = 32,
          limit_per_shard: int | None = None, shards: Sequence[str] | None = None) -> list[VariantStats]:
    """Build every shard of one variant, PII set and source from the template root `in_root`, under
    `out_root/<pii set>`."""
    version = input_version(pii_set, source, in_root)
    paths = shard_paths(source_dir(in_root, source), SHARD_PATTERN)
    if shards:
        paths = [path for path in paths if path.name in set(shards)]
    if not paths:
        raise FileNotFoundError(f"no input shards under {source_dir(in_root, source) / PARQUET_DIR}")
    out_dir = source_dir(pii_set_root(out_root, pii_set), source)
    jobs = [ShardJob(variant, pii_set, source, path, out_dir, version, limit_per_shard) for path in paths]
    return run_shards(build_shard, jobs, workers=workers, order=lambda stats: stats.shard)


def finalize(variant: str, pii_set: str, source: str, in_root: Path, out_root: Path) -> dict[str, object]:
    """Merge the shard stats into the source's `manifest.json`."""
    pii = PII_SET_BY_NAME[pii_set]
    version = input_version(pii_set, source, in_root)
    out_dir = source_dir(pii_set_root(out_root, pii_set), source)
    total = VariantStats()
    shard_stats = [VariantStats.from_dict(read_json(path)) for path in stats_paths(out_dir)]
    for stats in shard_stats:
        total.merge(stats)
    totals = total.as_dict()
    manifest: dict[str, object] = {
        "dataset": f"dataset_templates_{variant}/{pii_set}", "variant": variant, "pii_set": pii_set, "source": source,
        "derived_from": str(source_dir(in_root, source)), "template_version": version,
        "template_types": list(pii.template_types), "reverted_to_kept": sorted(total.reverted_by_type),
        "min_persons": MIN_PERSONS_BY_VARIANT[variant], "columns": variant_schema(version).names,
        "persona_semantics": ORDER_PERSONA_SEMANTICS,
        **({"value_id_semantics": VALUE_ID_SEMANTICS} if version >= TEMPLATE_VERSION_V3 else {}),
        "field_by_type": dict(pii.field_by_type), "field_by_kept_label": dict(FIELD_BY_KEPT_LABEL),
        "radar_train_commit_mirrored": RADAR_TRAIN_COMMIT, "n_shards": len(shard_stats),
        **{name: totals[name] for name in ("n_rows_in", "n_rows", "n_possible_leak", "ambiguous_name_parts")},
        **{name: totals[name] for name in VariantStats.counter_names()},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
    }
    write_manifest(out_dir / MANIFEST_NAME, manifest)
    return manifest


def check_row(pii: PiiSet, min_persons: int, source: str, original: Mapping[str, Any],
              row: Mapping[str, Any]) -> list[str]:
    """Problems with one variant row against its input row."""
    rebuilt = template_row(source, row)
    problems = [f"span {span} is not on its placeholder" for span in rebuilt.spans
                if rebuilt.template[int(span["start"]):int(span["end"])] != placeholder(str(span["type"]))]
    problems += [f"kept {kept} is not on its value" for kept in rebuilt.kept_pii
                 if rebuilt.template[int(kept["start"]):int(kept["end"])] != kept["value"]]
    texts = [fill_values(item["template"], [*item["spans"], *item["kept_pii"]])[0] for item in (original, row)]
    if texts[0] != texts[1]:
        problems.append("fills back to another text than its input row")
    if any(span["type"] not in pii.template_types for span in row["spans"]):
        problems.append("holds a placeholder outside its PII set")
    value_ids = [{item.get(VALUE_ID_FIELD) for item in (*r["spans"], *r["kept_pii"])} for r in (original, row)]
    if value_ids[0] != value_ids[1]:
        problems.append("value ids differ from the input row")
    expected, _ = with_order_personas(rebuilt, pii.field_by_type)
    personas = [int(item["persona"]) for item in (*row["spans"], *row["kept_pii"])]
    if personas != [int(item["persona"]) for item in (*expected.spans, *expected.kept_pii)]:
        problems.append("personas are not the order personas")
    persons = int(row[PERSONS_COLUMN])
    if persons != max(personas, default=0) or persons < min_persons:
        problems.append(f"persons {persons} disagrees with personas {sorted(set(personas))}")
    if set(range(1, persons + 1)) - set(personas):
        problems.append("a person number below K is unused")
    return problems


def check_shard(job: ShardJob, max_examples: int = 5) -> tuple[str, int, int, list[str]]:
    """Rows checked, rows with problems and the first problems of one written shard against its input shard. A
    variant shard holds a subsequence of its input shard in the same order, so both are streamed side by side."""
    pii, min_persons = PII_SET_BY_NAME[job.pii_set], MIN_PERSONS_BY_VARIANT[job.variant]
    written = iter_rows(job.out_dir / PARQUET_DIR / job.in_path.name)
    pending = next(written, None)
    problems: list[str] = []
    checked = bad = 0
    for original in iter_rows(job.in_path):
        if pending is None:
            break
        if original["source_id"] != pending["source_id"]:
            continue
        found = check_row(pii, min_persons, job.source, original, pending)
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
            for path in shard_paths(out_dir, SHARD_PATTERN)]
    results = sorted(run_shards(check_shard, jobs, workers=workers, order=lambda result: result))
    manifest = read_json(out_dir / MANIFEST_NAME)
    checked = sum(rows for _, rows, _, _ in results)
    problems = [problem for _, _, _, found in results for problem in found]
    if checked != manifest["n_rows"]:
        problems.append(f"{checked:,} rows on disk, manifest says {manifest['n_rows']:,}")
    if manifest.get("template_version") != version:
        problems.append(f"manifest says template_version {manifest.get('template_version')}, input is {version}")
    return checked, sum(bad for _, _, bad, _ in results), problems
