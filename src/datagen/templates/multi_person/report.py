"""The markdown report of a built dataset, and its validation documents as an evaluation set."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ...common.paths import TEMPLATES_ROOT
from .check import person_groups
from .common import (
    BUILD_STATS_NAME,
    EVAL_SET_DIR,
    REPORT_NAME,
    SOURCE_MULTI_PERSON,
    VALIDATION,
    WORK_DIR,
    Settings,
    count_tokens,
    dataset_shards,
    filled,
    filled_text,
)

EXAMPLES_PER_K = 3


def load_dataset(out_root: Path = TEMPLATES_ROOT) -> list[dict[str, Any]]:
    """Every row of the built dataset."""
    return [row for path in dataset_shards(out_root) for row in pq.read_table(path).to_pylist()]


def render_personas(row: Mapping[str, Any], limit: int = 1_500) -> str:
    """The template with every placeholder shown as `<P<n>:<TYPE>>`, for reading."""
    pieces, cursor = [], 0
    template = str(row["template"])
    for span in row["spans"]:
        pieces.append(template[cursor : span["start"]])
        pieces.append(f"<P{span['persona']}:{span['type']}>")
        cursor = span["end"]
    pieces.append(template[cursor:])
    text = "".join(pieces)
    return text if len(text) <= limit else f"{text[:limit]} [...]"


def _table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def _documents_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One line per document: K, composition, language, split, layout, row index and Qwen3 tokens."""
    frame = pd.DataFrame(
        {
            "k": [row["persons"] for row in rows],
            "composition": [row["composition"] for row in rows],
            "language": [row["language"] for row in rows],
            "split": [row["split"] for row in rows],
            "layout": [row["layout"] for row in rows],
            "row_idx": [row["row_idx"] for row in rows],
        }
    )
    tokens = dict(zip(frame["row_idx"], count_tokens([filled_text(row) for row in rows])))
    frame["tokens"] = frame["row_idx"].map(tokens)
    return frame


def _section(title: str, table: str) -> list[str]:
    return [f"## {title}", "", table, ""]


def _count_tables(frame: pd.DataFrame, settings: Settings) -> list[str]:
    """Documents per K and composition against the targets, and per language and K."""
    counts = frame.pivot_table(index="k", columns="composition", values="row_idx", aggfunc="count", fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["target"] = [settings.targets.get(k, 0) for k in counts.index]
    by_language = frame.pivot_table(index="language", columns="k", values="row_idx", aggfunc="count", fill_value=0)
    by_language["total"] = by_language.sum(axis=1)
    by_language = by_language.sort_values("total", ascending=False)
    return [*_section("Documents per K", _table(counts.reset_index())),
            *_section("Documents per language and K", _table(by_language.reset_index()))]


def _groups_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    held = Counter()
    for row in rows:
        for groups in person_groups(row).values():
            held[(row["persons"], len(groups))] += 1
    groups_frame = pd.DataFrame(
        [{"k": k, "groups": n, "persons": count} for (k, n), count in sorted(held.items())]
    ).pivot_table(index="k", columns="groups", values="persons", fill_value=0)
    return _section("Persons by core groups held (of 5)", _table(groups_frame.reset_index()))


def _shape_tables(frame: pd.DataFrame, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Token quantiles, layouts, block reuse and splits."""
    quantiles = frame.groupby("k")["tokens"].quantile([0.5, 0.9, 0.99]).unstack().round().astype(int)
    quantiles["max"] = frame.groupby("k")["tokens"].max()
    layouts = frame.groupby(["k", "layout"]).size().rename("documents").reset_index()
    uses = Counter((block["source"], block["row_idx"]) for row in rows for block in row["blocks"])
    reuse = Counter(uses.values())
    splits = frame.groupby(["k", "split"]).size().rename("documents").reset_index()
    return [
        *_section("Qwen3 tokens (original values filled in)", _table(quantiles.reset_index())),
        *_section("Layouts", _table(layouts)),
        *_section("Block reuse", _table(pd.DataFrame(sorted(reuse.items()), columns=["uses", "blocks"]))),
        *_section("Splits", _table(splits)),
    ]


def _examples(frame: pd.DataFrame, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["## Examples", ""]
    for k in sorted(frame["k"].unique()):
        chosen = [row for row in rows if row["persons"] == k][:EXAMPLES_PER_K]
        for row in chosen:
            lines += [f"### K={k} {row['composition']} {row['language']} ({row['layout']})", "", "```",
                      render_personas(row), "```", ""]
    return lines


def report(settings: Settings, *, out_root: Path = TEMPLATES_ROOT, work_dir: Path = WORK_DIR) -> str:
    """A markdown report of the built dataset: rows against the targets, languages, groups per person, token
    lengths, layouts, block reuse, shortfalls and examples. Written to `work_dir/report.md` too."""
    rows = load_dataset(out_root)
    frame = _documents_frame(rows)
    lines = [f"# multi_person build report ({len(rows):,} documents)", ""]
    lines += _count_tables(frame, settings)
    lines += _groups_table(rows)
    lines += _shape_tables(frame, rows)
    stats_path = work_dir / BUILD_STATS_NAME
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        lines += ["## Quotas and build statistics", "", "```json", json.dumps(stats, indent=1, sort_keys=True), "```", ""]
    lines += _examples(frame, rows)
    text = "\n".join(lines)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / REPORT_NAME).write_text(text, encoding="utf-8")
    return text


def eval_set(*, out_root: Path = TEMPLATES_ROOT, dest: Path = EVAL_SET_DIR) -> int:
    """The validation documents with their original values filled in and every span's person, as JSONL records for
    a persona-consistency test of a K-profile model."""
    rows = [row for row in load_dataset(out_root) if row["split"] == VALIDATION]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            text, spans = filled(row)
            record = {
                "sample_id": f"{SOURCE_MULTI_PERSON}:{row['row_idx']}",
                "source_id": row["source_id"],
                "language": row["language"],
                "persons": row["persons"],
                "composition": row["composition"],
                "text": text,
                "spans": [
                    {key: span[key] for key in ("start", "end", "type", "value", "source_label")}
                    | {"person": span["persona"]}
                    for span in spans
                ],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)
