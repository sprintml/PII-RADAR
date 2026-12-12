"""Verify a built template dataset: placeholder/value invariants at every span, unique ids, manifest counts.

Two leak reports never fail the check:
- a masked value standing verbatim elsewhere as a whole word;
- per number type, masked values whose other spelling still stands unmasked (`respelling_hits`, the v3 search).
  Expect ~0 from v3 on.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import MANIFEST_NAME, READ_BATCH_ROWS, UNVERSIONED_MANIFEST_VERSION, arrow_schema, built_version
from .multi_person.build import multi_person_arrow_schema
from .multi_person.common import SOURCE_MULTI_PERSON, appears
from .spellings import MATCH_FOLD, respelling_hits
from .types import RESPELLED_PLACEHOLDER_TYPES, placeholder

MIN_SURVIVOR_LENGTH = 4


class TooManyProblems(Exception):
    """The check stopped at `max_errors` problems; `errors` holds them."""

    def __init__(self, errors: Sequence[str]) -> None:
        super().__init__(f"{len(errors)} problems")
        self.errors = list(errors)


@dataclass
class DatasetCheck:
    """The invariant violations (`errors`), counts and leak reports of one source directory, filled shard by shard.

    Reaching `max_errors` violations raises `TooManyProblems`.
    """

    source: str
    max_errors: int
    errors: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_flagged: int = 0
    count_by_type: Counter[str] = field(default_factory=Counter)
    # Upstream annotates some mentions only; a surviving value string is reported, not failed.
    survivors: list[str] = field(default_factory=list)
    respelled_checked: Counter[str] = field(default_factory=Counter)
    respelled_survivors: Counter[str] = field(default_factory=Counter)
    respelled_examples: list[str] = field(default_factory=list)
    _seen_ids: set[str] = field(default_factory=set)

    def problem(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) >= self.max_errors:
            raise TooManyProblems(self.errors)

    def check_shard(self, path: Path, expected_schema: pa.Schema) -> None:
        parquet_file = pq.ParquetFile(path)
        if not parquet_file.schema_arrow.equals(expected_schema):
            self.problem(f"{path.name}: schema differs from the {self.source} schema")
        for batch in parquet_file.iter_batches(batch_size=READ_BATCH_ROWS):
            for row in batch.to_pylist():
                self.check_row(f"{path.name} row {row['row_idx']}", row)

    def check_row(self, where: str, row: Mapping[str, Any]) -> None:
        self.n_rows += 1
        template = row["template"]
        if row["source_id"] in self._seen_ids:
            self.problem(f"{where}: duplicate source_id {row['source_id']}")
        self._seen_ids.add(row["source_id"])
        self.n_flagged += int(row["possible_leak"])
        view = template.translate(MATCH_FOLD)
        respelled_seen: set[tuple[str, str]] = set()
        for span in row["spans"]:
            self.count_by_type[span["type"]] += 1
            if template[span["start"]:span["end"]] != placeholder(span["type"]):
                self.problem(f"{where}: span {span} is not a placeholder in the template")
            if not row["possible_leak"] and len(span["value"]) >= MIN_SURVIVOR_LENGTH and appears(span["value"], template):
                self.survivors.append(f"{where}: masked value {span['value']!r} survives")
            pair = (span["type"], span["value"])
            if span["type"] in RESPELLED_PLACEHOLDER_TYPES and pair not in respelled_seen:
                respelled_seen.add(pair)
                self._check_respellings(where, template, view, span)
        for kept in row["kept_pii"]:
            if template[kept["start"]:kept["end"]] != kept["value"]:
                self.problem(f"{where}: kept span {kept} does not match the template")
        if row["n_masked"] != len(row["spans"]):
            self.problem(f"{where}: n_masked {row['n_masked']} != {len(row['spans'])}")

    def _check_respellings(self, where: str, template: str, view: str, span: Mapping[str, Any]) -> None:
        """Whether another spelling of a masked number still stands unmasked in the template."""
        self.respelled_checked[span["type"]] += 1
        hits = respelling_hits(view, span["value"], span["type"], [])
        if hits:
            self.respelled_survivors[span["type"]] += 1
            if len(self.respelled_examples) < self.max_errors:
                start, end = hits[0]
                self.respelled_examples.append(f"{where}: {span['type']} "
                                               f"{span['value']!r} also stands as {template[start:end]!r}")

    def check_manifest(self, out_dir: Path) -> None:
        """The manifest's row and type counts against the shards, when there is a manifest."""
        manifest_path = out_dir / MANIFEST_NAME
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["n_rows"] != self.n_rows:
                self.problem(f"manifest n_rows {manifest['n_rows']} != {self.n_rows} rows on disk")
            if manifest["count_by_type"] != dict(sorted(self.count_by_type.items())):
                self.problem("manifest count_by_type differs from the shards")


def check_dataset(source: str, out_dir: Path, paths: Sequence[Path], *, max_errors: int) -> DatasetCheck:
    """Stream every shard of one source directory, then its manifest; raises `TooManyProblems` at `max_errors`."""
    version = built_version(out_dir) or UNVERSIONED_MANIFEST_VERSION
    expected_schema = multi_person_arrow_schema() if source == SOURCE_MULTI_PERSON else arrow_schema(version)
    result = DatasetCheck(source, max_errors)
    for path in paths:
        result.check_shard(path, expected_schema)
    result.check_manifest(out_dir)
    return result
