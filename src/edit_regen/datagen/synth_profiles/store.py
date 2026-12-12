"""Random access into the built synthetic-profile parquet shards.

Regions own contiguous blocks of the global index and shards stride it, so a profile is addressed by
`global = region_start + position % region_count`, `shard = global % num_shards`,
`row = global // num_shards` with no scanning. A small LRU holds decoded shards; only the region
and sex columns are materialised as lists.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..pii_quality.regions import DEFAULT_REGION_BY_LANGUAGE, FALLBACK_REGIONS
from .constants import DEFAULT_OUT_ROOT, META_FIELDS, PII_FIELDS
from .countries import offsets_for
from .writer import PARQUET_DIR

# Canonical twins the swap path needs: an ISO date and a plain "Given Family" name.
DEFAULT_EXTRA_COLUMNS = ("name_canonical", "date_of_birth_canonical")
DEFAULT_COLUMNS = (*META_FIELDS, *PII_FIELDS, *DEFAULT_EXTRA_COLUMNS)
DEFAULT_SHARD_CACHE_SIZE = 8
MANIFEST_FILENAME = "manifest.json"
REGION_FIELD = "region"
SEX_FIELD = "sex"


@dataclass(frozen=True)
class _Shard:
    """One decoded parquet shard: probe columns as lists, values still Arrow until extracted."""

    table: object
    regions: list
    sexes: list

    def value(self, name: str, row: int) -> object:
        return self.table.column(name)[row].as_py()

    def profile(self, row: int) -> dict[str, object]:
        return self.table.slice(row, 1).to_pylist()[0]


class ProfileStore:
    """Deterministic random access to the synthetic-profile parquet shards."""

    def __init__(
        self,
        root: Path = DEFAULT_OUT_ROOT,
        *,
        columns: Sequence[str] = DEFAULT_COLUMNS,
        shard_cache_size: int = DEFAULT_SHARD_CACHE_SIZE,
    ) -> None:
        manifest = json.loads((root / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        self.num_shards = int(manifest["num_shards"])
        self.count_by_region = {
            str(region): int(count) for region, count in manifest["count_by_region"].items()
        }
        self.offsets = offsets_for(self.count_by_region)
        self.n_records = sum(self.count_by_region.values())
        # `pick` needs the region and sex columns to verify a probed row.
        self.columns = tuple(dict.fromkeys((REGION_FIELD, SEX_FIELD, *columns)))
        self._parquet_dir = root / PARQUET_DIR
        self._shard_cache_size = shard_cache_size
        self._shards: OrderedDict[int, _Shard] = OrderedDict()

    def resolve_region(self, region: str | None, language: str | None = None) -> str:
        """The store region for a record: its own when built, else a language / prevalence fallback."""
        if region in self.offsets:
            return str(region)
        by_language = DEFAULT_REGION_BY_LANGUAGE.get(language or "")
        if by_language in self.offsets:
            return str(by_language)
        for fallback in FALLBACK_REGIONS:
            if fallback in self.offsets:
                return fallback
        raise LookupError("no fallback region is present in the profile store")

    def shard_of(self, region: str, position: int) -> int:
        """Which parquet shard holds `position % count` of `region`; lets callers batch by shard."""
        start, count = self.offsets[region]
        return (start + position % count) % self.num_shards

    def pick(
        self,
        region: str,
        position: int,
        *,
        sex: str | None = None,
        required_fields: Sequence[str] = (),
    ) -> dict[str, object]:
        """The profile at `position % count` within `region`, preferring one that fits the record.

        Rows of the same shard are probed cyclically for one carrying every `required_fields` value;
        a populated requirement outranks the sex match, and with no fit the base profile is returned.
        """
        start, count = self.offsets[region]
        global_index = start + position % count
        shard_index, row = global_index % self.num_shards, global_index // self.num_shards
        shard = self._shard(shard_index)
        required = [field for field in required_fields if field in self.columns]
        n_rows = len(shard.regions)
        sex_passes = (True, False) if sex is not None else (False,)
        for require_sex in sex_passes:
            for step in range(n_rows):
                candidate = (row + step) % n_rows
                if shard.regions[candidate] != region:
                    continue
                if require_sex and str(shard.sexes[candidate]).lower() != sex:
                    continue
                if any(not shard.value(field, candidate) for field in required):
                    continue
                return shard.profile(candidate)
        return shard.profile(row)

    def _shard(self, shard_index: int) -> _Shard:
        cached = self._shards.get(shard_index)
        if cached is not None:
            self._shards.move_to_end(shard_index)
            return cached
        import pyarrow.parquet as pq

        path = self._parquet_dir / f"part-{shard_index:05d}-of-{self.num_shards:05d}.parquet"
        table = pq.ParquetFile(path).read(columns=list(self.columns))
        shard = _Shard(
            table=table,
            regions=table.column(REGION_FIELD).to_pylist(),
            sexes=table.column(SEX_FIELD).to_pylist(),
        )
        self._shards[shard_index] = shard
        while len(self._shards) > self._shard_cache_size:
            self._shards.popitem(last=False)
        return shard
