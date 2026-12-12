"""How many documents of a v3 template build hold two or more values of a type: the pool that teaches "a -> a',
b -> b'". Also counts name mentions left ambiguous (a part contained in two people) and, for OpenPII, the agreement
with the upstream `label_index` (the span `persona`), which counts distinct values per label."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import iter_rows
from .openpii import SOURCE_OPENPII
from .types import NAME_TYPE_SET
from .value_ids import FAMILY_BY_TYPE, NAME_FAMILY, VALUE_ID_FIELD, cluster_names

MULTI_VALUE = 2
COLUMNS = ("template", "spans")


@dataclass
class ValueIdReport:
    """Per value family: rows holding it, rows holding `MULTI_VALUE`+ distinct values of it, and the most values."""

    source: str
    n_rows: int = 0
    rows_with: Counter[str] = field(default_factory=Counter)
    rows_with_several: Counter[str] = field(default_factory=Counter)
    max_values: Counter[str] = field(default_factory=Counter)
    rows_with_any_several: int = 0
    ambiguous_mentions: int = 0
    rows_with_ambiguity: int = 0
    # OpenPII: does one (type, label_index) hold one value id, and one value id one (type, label_index)?
    index_groups: int = 0
    index_groups_one_id: int = 0
    id_groups: int = 0
    id_groups_one_index: int = 0

    def add_row(self, row: Mapping[str, Any]) -> None:
        self.n_rows += 1
        ids_by_family: dict[str, set[int]] = defaultdict(set)
        for span in row["spans"]:
            ids_by_family[FAMILY_BY_TYPE.get(span["type"], span["type"])].add(span[VALUE_ID_FIELD])
        several = False
        for family, ids in ids_by_family.items():
            self.rows_with[family] += 1
            self.max_values[family] = max(self.max_values[family], len(ids))
            if len(ids) >= MULTI_VALUE:
                self.rows_with_several[family] += 1
                several = True
        self.rows_with_any_several += int(several)
        if NAME_FAMILY in ids_by_family:
            ambiguous = cluster_names(row["template"], row["spans"]).ambiguous
            self.ambiguous_mentions += ambiguous
            self.rows_with_ambiguity += int(ambiguous > 0)
        if self.source == SOURCE_OPENPII:
            self._add_label_index_agreement(row["spans"])

    def _add_label_index_agreement(self, spans: Sequence[Mapping[str, Any]]) -> None:
        ids_by_index: dict[tuple[str, int], set[int]] = defaultdict(set)
        indices_by_id: dict[int, set[tuple[str, int]]] = defaultdict(set)
        for span in spans:
            if span["type"] in NAME_TYPE_SET:
                continue
            index = (span["type"], span["persona"])
            ids_by_index[index].add(span[VALUE_ID_FIELD])
            indices_by_id[span[VALUE_ID_FIELD]].add(index)
        self.index_groups += len(ids_by_index)
        self.index_groups_one_id += sum(len(ids) == 1 for ids in ids_by_index.values())
        self.id_groups += len(indices_by_id)
        self.id_groups_one_index += sum(len(indices) == 1 for indices in indices_by_id.values())


def value_id_report(source: str, paths: Sequence[Path]) -> ValueIdReport:
    """Stream every shard of one source."""
    report = ValueIdReport(source)
    for path in paths:
        for row in iter_rows(path, list(COLUMNS)):
            report.add_row(row)
    return report
