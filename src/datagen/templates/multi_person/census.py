"""The census: every OpenPII and Privasis template's eligibility as a block, its persons, groups, tokens and bucket."""

from __future__ import annotations

import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import reduce
from operator import and_
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ...common.paths import TEMPLATES_ROOT
from ..privasis import SOURCE_PRIVASIS
from ..types import NAME_TYPE_SET, PLACEHOLDER_RE
from .common import (
    NATURAL,
    SINGLE,
    TEMPLATE_COLUMNS,
    TEMPLATE_SOURCES,
    V1_TYPE_SET,
    WORK_DIR,
    count_tokens,
    filled_text,
    radar_bucket,
    shard_number,
    surviving_value,
    template_shards,
)
from .persons import OWNED_TYPES, SEVERAL_PERSONS, TemplateRecord, privasis_attribution, single_attribution

CENSUS_DIR: Final = "census"
POSSIBLE_LEAK: Final = "possible_leak"
UNLOCATED: Final = "unlocated"
# A missed name or profile value would stay in the text verbatim, as a person nobody's profile describes.
UNLOCATED_TYPES: Final = NAME_TYPE_SET | OWNED_TYPES
SURVIVOR: Final = "survivor"
# A v1 placeholder string that is no span: an XML tag named like a type (`<DOB><DOB></DOB>`) reads as a placeholder
# to anything that parses the text rather than the offsets.
LITERAL_PLACEHOLDER: Final = "literal_placeholder"
CENSUS_SCHEMA: Final = pa.schema(
    [
        ("source", pa.string()),
        ("shard", pa.int16()),
        ("position", pa.int32()),
        ("row_idx", pa.int64()),
        ("source_id", pa.string()),
        ("language", pa.string()),
        ("bucket", pa.int8()),
        ("kind", pa.string()),
        ("reason", pa.string()),
        ("persons", pa.int8()),
        ("min_groups", pa.int8()),
        ("groups_mask", pa.int8()),
        ("max_values", pa.int16()),
        ("tokens", pa.int32()),
    ]
)


def literal_placeholder(row: TemplateRecord) -> bool:
    """Whether the template holds a v1 placeholder string that is not one of its spans."""
    spans = {(span["start"], span["end"]) for span in row["spans"]}
    return any(
        (match.start(), match.end()) not in spans
        for match in PLACEHOLDER_RE.finditer(str(row["template"]))
        if match.group(1) in V1_TYPE_SET
    )


# --- Census --------------------------------------------------------------------------------------------------------


def census_row(row: TemplateRecord, source: str) -> dict[str, Any]:
    """One template's eligibility as a block: its kind (single, natural or '' with the reason), its persons, their
    fewest core groups, the groups all of them hold, and the most values one of them owns of one field."""
    out: dict[str, Any] = {"kind": "", "reason": "", "persons": 0, "min_groups": 0, "groups_mask": 0, "max_values": 0}
    if row["possible_leak"]:
        return {**out, "reason": POSSIBLE_LEAK}
    if any(item["type"] in UNLOCATED_TYPES for item in row["unlocated"]):
        return {**out, "reason": UNLOCATED}
    if surviving_value(row):
        return {**out, "reason": SURVIVOR}
    if literal_placeholder(row):
        return {**out, "reason": LITERAL_PLACEHOLDER}
    attribution, kind = single_attribution(row, source), SINGLE
    if source == SOURCE_PRIVASIS and attribution.reason == SEVERAL_PERSONS:
        attribution, kind = privasis_attribution(row), NATURAL
    if not attribution.ok:
        return {**out, "reason": attribution.reason}
    people = attribution.persons
    return {
        **out,
        "kind": kind,
        "persons": len(people),
        "min_groups": min(len(person.groups) for person in people),
        "groups_mask": reduce(and_, (person.groups_mask for person in people)),
        "max_values": max(person.max_values for person in people),
    }


@dataclass(frozen=True)
class CensusTask:
    """One template shard to census."""

    source: str
    path: str
    out_path: str


def census_shard(task: CensusTask) -> dict[str, int]:
    """Census one shard to `task.out_path`; the reasons tally comes back."""
    path = Path(task.path)
    shard = shard_number(path)
    rows: list[dict[str, Any]] = []
    position = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_048, columns=list(TEMPLATE_COLUMNS)):
        records = batch.to_pylist()
        outs = [census_row(record, task.source) for record in records]
        eligible = [index for index, out in enumerate(outs) if out["kind"]]
        tokens = count_tokens([filled_text(records[index]) for index in eligible])
        tokens_by_index = dict(zip(eligible, tokens))
        for index, (record, out) in enumerate(zip(records, outs)):
            rows.append(
                {
                    "source": task.source,
                    "shard": shard,
                    "position": position + index,
                    "row_idx": record["row_idx"],
                    "source_id": record["source_id"],
                    "language": record["language"],
                    "bucket": radar_bucket(task.source, record["row_idx"], record["source_id"]),
                    **out,
                    "tokens": tokens_by_index.get(index, -1),
                }
            )
        position += len(records)
    pq.write_table(pa.Table.from_pylist(rows, schema=CENSUS_SCHEMA), task.out_path)
    return dict(Counter(f"{row['kind'] or 'none'}:{row['reason'] or 'ok'}" for row in rows))


def census(
    *,
    templates_root: Path = TEMPLATES_ROOT,
    work_dir: Path = WORK_DIR,
    workers: int = 32,
) -> dict[str, int]:
    """Census every template of both sources into `work_dir/census/<source>.<shard>.parquet`."""
    out_dir = work_dir / CENSUS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        CensusTask(source, str(path), str(out_dir / f"{source}.{shard_number(path):05d}.parquet"))
        for source in TEMPLATE_SOURCES
        for path in template_shards(templates_root, source)
    ]
    tally: Counter[str] = Counter()
    # Fork: the parent has imported `benchmarks.persons` (matplotlib, pandas, the eval) once.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for counts in pool.map(census_shard, tasks):
            tally.update(counts)
    return dict(sorted(tally.items()))


def load_census(work_dir: Path = WORK_DIR) -> pd.DataFrame:
    """Every template's census row."""
    paths = sorted((work_dir / CENSUS_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no census under {work_dir / CENSUS_DIR}; run the census first")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
