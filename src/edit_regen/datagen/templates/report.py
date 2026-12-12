"""Occurrence statistics over a built template dataset: masked types, kept labels, misses, per language.

Streams the parquet shards once (spans, kept_pii and unlocated columns only) and caches the tallies as
JSON, so the notebook re-reads a few kilobytes instead of a few gigabytes.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..synth_profiles.writer import PARQUET_DIR
from .types import NAME_TYPES, TEMPLATE_TYPES

STATS_COLUMNS = ("language", "spans", "kept_pii", "unlocated", "possible_leak")
BATCH_SIZE = 20_000
DEFAULT_CACHE_DIR = Path("out") / "templates"
MAX_HISTOGRAM_BIN = 30


@dataclass
class TypeStats:
    """Every tally the occurrence notebook reports for one source."""

    source: str = ""
    n_rows: int = 0
    n_possible_leak: int = 0
    occurrences_by_type: Counter[str] = field(default_factory=Counter)
    docs_by_type: Counter[str] = field(default_factory=Counter)
    kept_by_label: Counter[str] = field(default_factory=Counter)
    kept_docs_by_label: Counter[str] = field(default_factory=Counter)
    unlocated_by_type: Counter[str] = field(default_factory=Counter)
    unlocated_docs_by_type: Counter[str] = field(default_factory=Counter)
    subject_occurrences_by_type: Counter[str] = field(default_factory=Counter)
    occurrences_by_language_type: Counter[str] = field(default_factory=Counter)
    docs_by_language: Counter[str] = field(default_factory=Counter)
    masked_per_doc_histogram: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        # `dataclasses.asdict` rebuilds a Counter from (key, value) pairs and counts the pairs instead.
        return {
            name: dict(sorted(value.items())) if isinstance(value, Counter) else value
            for name, value in vars(self).items()
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> TypeStats:
        stats = cls(source=str(payload["source"]), n_rows=int(payload["n_rows"]),
                    n_possible_leak=int(payload["n_possible_leak"]))
        for name in payload:
            if isinstance(getattr(stats, name, None), Counter):
                getattr(stats, name).update({str(k): int(v) for k, v in dict(payload[name]).items()})
        return stats


def language_type_key(language: str, type_name: str) -> str:
    return f"{language}|{type_name}"


def _flatten(batch: pa.RecordBatch, column: str, fields: tuple[str, ...]) -> pd.DataFrame:
    """One row per list element of `column` with its parent row index and the requested struct fields."""
    values = batch.column(column)
    flat = pc.list_flatten(values)
    frame = pd.DataFrame({name: pc.struct_field(flat, name).to_pandas() for name in fields})
    frame["row"] = pc.list_parent_indices(values).to_pandas()
    return frame


def _add_batch(stats: TypeStats, batch: pa.RecordBatch) -> None:
    n = batch.num_rows
    stats.n_rows += n
    stats.n_possible_leak += int(pc.sum(batch.column("possible_leak")).as_py() or 0)
    languages = batch.column("language").to_pandas()
    stats.docs_by_language.update(languages.value_counts().to_dict())

    spans = _flatten(batch, "spans", ("type", "persona"))
    stats.occurrences_by_type.update(spans["type"].value_counts().to_dict())
    stats.docs_by_type.update(spans.drop_duplicates(["row", "type"])["type"].value_counts().to_dict())
    stats.subject_occurrences_by_type.update(spans.loc[spans["persona"] == 1, "type"].value_counts().to_dict())
    spans["language"] = languages.to_numpy()[spans["row"].to_numpy()]
    by_lang = spans.groupby(["language", "type"]).size()
    stats.occurrences_by_language_type.update(
        {language_type_key(language, type_name): int(count) for (language, type_name), count in by_lang.items()}
    )
    per_doc = pc.list_value_length(batch.column("spans")).to_pandas().clip(upper=MAX_HISTOGRAM_BIN)
    stats.masked_per_doc_histogram.update({str(k): int(v) for k, v in per_doc.value_counts().items()})

    kept = _flatten(batch, "kept_pii", ("label",))
    stats.kept_by_label.update(kept["label"].value_counts().to_dict())
    stats.kept_docs_by_label.update(kept.drop_duplicates(["row", "label"])["label"].value_counts().to_dict())

    unlocated = _flatten(batch, "unlocated", ("type",))
    stats.unlocated_by_type.update(unlocated["type"].value_counts().to_dict())
    stats.unlocated_docs_by_type.update(unlocated.drop_duplicates(["row", "type"])["type"].value_counts().to_dict())


def shard_paths(source_dir: Path) -> list[Path]:
    return sorted((Path(source_dir) / PARQUET_DIR).glob("*.parquet"))


def _iter_batches(paths: list[Path]) -> Iterator[pa.RecordBatch]:
    for path in paths:
        yield from pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=list(STATS_COLUMNS))


def collect_type_stats(source_dir: Path, *, source: str = "") -> TypeStats:
    """Tally one source's shards; `source` defaults to the directory name."""
    stats = TypeStats(source=source or Path(source_dir).name)
    for batch in _iter_batches(shard_paths(source_dir)):
        _add_batch(stats, batch)
    return stats


def load_or_collect(source_dir: Path, *, cache_dir: Path = DEFAULT_CACHE_DIR, force: bool = False) -> TypeStats | None:
    """Cached tallies for one source, or None when the source has no shards yet.

    The cache is keyed on the shard count and their total size, so a rebuilt dataset invalidates it.
    """
    paths = shard_paths(source_dir)
    if not paths:
        return None
    fingerprint = {"n_shards": len(paths), "n_bytes": sum(p.stat().st_size for p in paths)}
    cache_path = Path(cache_dir) / f"{Path(source_dir).name}_type_stats.json"
    if cache_path.exists() and not force:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("fingerprint") == fingerprint:
            return TypeStats.from_dict(payload["stats"])
    stats = collect_type_stats(source_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"fingerprint": fingerprint, "stats": stats.as_dict()}, indent=2), encoding="utf-8")
    return stats


def occurrence_table(stats_by_source: Mapping[str, TypeStats]) -> pd.DataFrame:
    """One row per (type, source): occurrences, documents with the type, mean per document, per 1k docs."""
    rows = []
    for source, stats in stats_by_source.items():
        for type_name in TEMPLATE_TYPES:
            occurrences = stats.occurrences_by_type.get(type_name, 0)
            docs = stats.docs_by_type.get(type_name, 0)
            rows.append({
                "type": type_name,
                "source": source,
                "occurrences": occurrences,
                "documents": docs,
                "doc_share": docs / stats.n_rows if stats.n_rows else 0.0,
                "per_1k_docs": 1000 * occurrences / stats.n_rows if stats.n_rows else 0.0,
                "mean_per_doc_with_type": occurrences / docs if docs else 0.0,
                "subject_share": stats.subject_occurrences_by_type.get(type_name, 0) / occurrences if occurrences else float("nan"),
                "unlocated": stats.unlocated_by_type.get(type_name, 0),
            })
    return pd.DataFrame(rows)


def kept_table(stats_by_source: Mapping[str, TypeStats]) -> pd.DataFrame:
    rows = [
        {"label": label, "source": source, "occurrences": count,
         "documents": stats.kept_docs_by_label.get(label, 0),
         "per_1k_docs": 1000 * count / stats.n_rows if stats.n_rows else 0.0}
        for source, stats in stats_by_source.items()
        for label, count in stats.kept_by_label.most_common()
    ]
    return pd.DataFrame(rows)


def language_share_table(stats: TypeStats, *, top_languages: int = 15) -> pd.DataFrame:
    """Occurrences per document by (language, type) for the most frequent languages; names grouped."""
    rows = []
    for key, count in stats.occurrences_by_language_type.items():
        language, type_name = key.split("|", 1)
        rows.append({"language": language, "type": type_name, "occurrences": count})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    languages = [lang for lang, _ in stats.docs_by_language.most_common(top_languages)]
    frame = frame[frame["language"].isin(languages)]
    pivot = frame.pivot_table(index="language", columns="type", values="occurrences", aggfunc="sum", fill_value=0)
    docs = pd.Series(stats.docs_by_language)
    pivot = pivot.div(docs.reindex(pivot.index), axis=0)
    ordered = [t for t in TEMPLATE_TYPES if t in pivot.columns]
    return pivot.loc[languages, ordered]


def name_group_note(stats: TypeStats) -> str:
    total = sum(stats.occurrences_by_type.get(t, 0) for t in NAME_TYPES)
    parts = ", ".join(f"{t} {stats.occurrences_by_type.get(t, 0):,}" for t in NAME_TYPES)
    return f"{stats.source}: {total:,} name occurrences ({parts})"
