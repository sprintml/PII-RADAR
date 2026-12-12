"""Writing the dataset: the multi-person schema, document numbering and salted ids, the shards and the manifest."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa

from ...benchmarks.persons import PERSONS_VERSION
from ...common.paths import TEMPLATES_ROOT
from ...synth_profiles.writer import JSONL_DIR, PARQUET_DIR, write_manifest
from ..dataset import DATASET_NAME, MANIFEST_NAME, arrow_schema, git_commit, shard_stem, shard_writer, source_dir
from ..types import PLACEHOLDER_FORMAT, TEMPLATE_TYPES_V1, TEMPLATE_VERSION_V2
from .assemble import assemble, load_blocks
from .census import load_census
from .common import (
    BUILD_STATS_NAME,
    BUILD_VERSION,
    DEFAULT_NUM_SHARDS,
    SOURCE_MULTI_PERSON,
    WORK_DIR,
    Settings,
    rng_for,
    salted_source_id,
    split_of,
)
from .plan import Quotas, candidates, plan_documents, plan_quotas

PERSONA_SEMANTICS: Final = (
    "person number 1..K in the order of the persons' first name mention (header included); "
    "every value a person owns carries its number"
)
SPLIT_RULE: Final = (
    "bucket = int(sha256('multi_person:<row_idx>:<source_id>').hexdigest(), 16) % 100 = smallest bucket of the "
    "document's blocks (each `<source>:<row_idx>:<source_id>`); validation when bucket < validation_percent"
)


# --- Writing -------------------------------------------------------------------------------------------------------


def multi_person_arrow_schema() -> pa.Schema:
    """The template schema (`export.arrow_schema`) plus the persons, composition, layout, split and blocks."""
    block_struct = pa.struct(
        [
            ("source", pa.string()),
            ("source_id", pa.string()),
            ("row_idx", pa.int64()),
            ("start", pa.int32()),
            ("end", pa.int32()),
            ("bucket", pa.int8()),
            ("persons", pa.list_(pa.int16())),
        ]
    )
    extra = [
        ("persons", pa.int8()),
        ("composition", pa.string()),
        ("layout", pa.string()),
        ("bucket", pa.int8()),
        ("split", pa.string()),
        ("blocks", pa.list_(block_struct)),
    ]
    # Built from the v1 templates, so the v1/v2 layout (no `value_id`) whatever the current template version.
    schema = arrow_schema(TEMPLATE_VERSION_V2)
    for name, type_ in extra:
        schema = schema.append(pa.field(name, type_))
    return schema


def finalize_rows(rows: list[dict[str, Any]], settings: Settings) -> list[dict[str, Any]]:
    """Shuffle the documents (regen_train configs read strides), number them, and give each a `source_id` whose
    document id lands in the bucket of its blocks."""
    order = list(range(len(rows)))
    rng_for(settings, "finalize").shuffle(order)
    out = []
    for row_idx, index in enumerate(order):
        row = rows[index]
        base = f"mp{BUILD_VERSION}-k{row['persons']}-{row['composition']}-{index:06d}"
        out.append(
            {
                **row,
                "source": SOURCE_MULTI_PERSON,
                "row_idx": row_idx,
                "source_id": salted_source_id(row_idx, base, row["bucket"]),
                "split": split_of(row["bucket"], settings.validation_percent),
            }
        )
    return out


def write_dataset(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    num_shards: int,
    jsonl: bool = True,
    overwrite: bool = False,
) -> list[Path]:
    """Write `rows` as `num_shards` contiguous parquet shards (and gzipped JSONL mirrors) under `out_dir`."""
    parquet_dir, jsonl_dir = out_dir / PARQUET_DIR, out_dir / JSONL_DIR
    existing = [*parquet_dir.glob("*.parquet"), *jsonl_dir.glob("*.jsonl.gz"), out_dir / MANIFEST_NAME]
    existing = [path for path in existing if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a build; pass overwrite=True to replace it")
    for path in existing:
        path.unlink()
    parquet_dir.mkdir(parents=True, exist_ok=True)
    schema = multi_person_arrow_schema()
    bounds = np.linspace(0, len(rows), num_shards + 1).round().astype(int)
    paths = []
    for index, (start, end) in enumerate(itertools.pairwise(bounds)):
        stem = shard_stem(index, num_shards)
        with shard_writer(out_dir, stem, schema, jsonl=jsonl) as writer:
            for row in rows[start:end]:
                writer.write({name: row[name] for name in schema.names})
        paths.append(parquet_dir / f"{stem}.parquet")
    return paths


def manifest(rows: Sequence[Mapping[str, Any]], settings: Settings, quotas: Quotas, stats: Mapping[str, int]) -> dict:
    """The dataset's `manifest.json`: the template manifest's keys plus the multi-person counts and contract."""
    count_by_type = Counter(span["type"] for row in rows for span in row["spans"])
    kept_label_counts = Counter(item["label"] for row in rows for item in row["kept_pii"])
    by = defaultdict(Counter)
    for row in rows:
        by["rows_by_k"][str(row["persons"])] += 1
        by["rows_by_composition"][f"k{row['persons']}:{row['composition']}"] += 1
        by["rows_by_language"][row["language"]] += 1
        by["rows_by_split"][row["split"]] += 1
        by["rows_by_layout"][row["layout"]] += 1
    return {
        "dataset": DATASET_NAME,
        "source": SOURCE_MULTI_PERSON,
        "build_version": BUILD_VERSION,
        "n_rows": len(rows),
        "columns": multi_person_arrow_schema().names,
        "placeholder_format": PLACEHOLDER_FORMAT,
        "template_types": list(TEMPLATE_TYPES_V1),
        "count_by_type": dict(sorted(count_by_type.items())),
        "kept_label_counts": dict(sorted(kept_label_counts.items())),
        "n_possible_leak": 0,
        **{name: dict(sorted(counter.items())) for name, counter in sorted(by.items())},
        "persona_semantics": PERSONA_SEMANTICS,
        "split_rule": SPLIT_RULE,
        "validation_percent": settings.validation_percent,
        "settings": settings.as_dict(),
        "quotas": quotas.as_dict(),
        "build_stats": dict(sorted(stats.items())),
        "persons_version": PERSONS_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }


def build(
    settings: Settings,
    *,
    templates_root: Path = TEMPLATES_ROOT,
    out_root: Path = TEMPLATES_ROOT,
    work_dir: Path = WORK_DIR,
    workers: int = 32,
    num_shards: int = DEFAULT_NUM_SHARDS,
    jsonl: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Plan, assemble and write the dataset from the census; the manifest is written last."""
    blocks = candidates(load_census(work_dir), settings)
    quotas = plan_quotas(blocks, settings)
    plans, reserves, shortfall = plan_documents(blocks, quotas, settings)
    refs = {ref for plan in plans for ref in plan.refs} | {ref for refs in reserves.values() for ref in refs}
    loaded = load_blocks(refs, blocks, templates_root=templates_root, workers=workers)
    rows, stats = assemble(plans, loaded, reserves, settings)
    stats.update({f"plan_{key}": count for key, count in shortfall.items()})
    rows = finalize_rows(rows, settings)
    out_dir = source_dir(out_root, SOURCE_MULTI_PERSON)
    write_dataset(rows, out_dir, num_shards=num_shards, jsonl=jsonl, overwrite=overwrite)
    payload = manifest(rows, settings, quotas, stats)
    write_manifest(work_dir / BUILD_STATS_NAME, {"quotas": quotas.as_dict(), "build_stats": payload["build_stats"]})
    write_manifest(out_dir / MANIFEST_NAME, payload)
    return payload
