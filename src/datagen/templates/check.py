"""Verify a built template dataset: placeholder/value invariants at every span, unique ids, manifest counts.

Two leak reports never fail the check: a masked value standing verbatim elsewhere as a whole word (upstream annotates
some mentions only), and per number type, masked values whose other spelling still stands unmasked (`respelling_hits`,
the v3 search; expect ~0 from v3 on).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .dataset import MANIFEST_NAME, UNVERSIONED_MANIFEST_VERSION, arrow_schema, built_version, iter_rows, read_json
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
    """The invariant violations (`errors`), counts and leak reports of one source directory, filled row by row;
    reaching `max_errors` violations raises `TooManyProblems`."""

    source: str
    max_errors: int
    errors: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_flagged: int = 0
    count_by_type: Counter[str] = field(default_factory=Counter)
    survivors: list[str] = field(default_factory=list)
    respelled_checked: Counter[str] = field(default_factory=Counter)
    respelled_survivors: Counter[str] = field(default_factory=Counter)
    respelled_examples: list[str] = field(default_factory=list)
    _seen_ids: set[str] = field(default_factory=set)

    def problem(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) >= self.max_errors:
            raise TooManyProblems(self.errors)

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
            type_name, value = span["type"], span["value"]
            self.count_by_type[type_name] += 1
            if template[span["start"]:span["end"]] != placeholder(type_name):
                self.problem(f"{where}: span {span} is not a placeholder in the template")
            if not row["possible_leak"] and len(value) >= MIN_SURVIVOR_LENGTH and appears(value, template):
                self.survivors.append(f"{where}: masked value {value!r} survives")
            if type_name not in RESPELLED_PLACEHOLDER_TYPES or (type_name, value) in respelled_seen:
                continue
            respelled_seen.add((type_name, value))
            self.respelled_checked[type_name] += 1
            if hits := respelling_hits(view, value, type_name, []):
                self.respelled_survivors[type_name] += 1
                if len(self.respelled_examples) < self.max_errors:
                    start, end = hits[0]
                    self.respelled_examples.append(f"{where}: {type_name} {value!r} also stands as "
                                                   f"{template[start:end]!r}")
        for kept in row["kept_pii"]:
            if template[kept["start"]:kept["end"]] != kept["value"]:
                self.problem(f"{where}: kept span {kept} does not match the template")
        if row["n_masked"] != len(row["spans"]):
            self.problem(f"{where}: n_masked {row['n_masked']} != {len(row['spans'])}")


def check_dataset(source: str, out_dir: Path, paths: Sequence[Path], *, max_errors: int) -> DatasetCheck:
    """Stream every shard of one source directory, then its manifest's row and type counts when it has one; raises
    `TooManyProblems` at `max_errors`."""
    version = built_version(out_dir) or UNVERSIONED_MANIFEST_VERSION
    expected_schema = multi_person_arrow_schema() if source == SOURCE_MULTI_PERSON else arrow_schema(version)
    result = DatasetCheck(source, max_errors)
    for path in paths:
        if not pq.ParquetFile(path).schema_arrow.equals(expected_schema):
            result.problem(f"{path.name}: schema differs from the {source} schema")
        for row in iter_rows(path):
            result.check_row(f"{path.name} row {row['row_idx']}", row)
    if (out_dir / MANIFEST_NAME).exists():
        manifest = read_json(out_dir / MANIFEST_NAME)
        if manifest["n_rows"] != result.n_rows:
            result.problem(f"manifest n_rows {manifest['n_rows']} != {result.n_rows} rows on disk")
        if manifest["count_by_type"] != dict(sorted(result.count_by_type.items())):
            result.problem("manifest count_by_type differs from the shards")
    return result
