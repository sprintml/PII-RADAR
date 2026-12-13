"""Runtime access to the resource pack.

Every table is memory-mapped through Arrow so forked workers share one copy through the page cache.
Nothing here computes anything; work belongs in `resources_build`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from .documents import ModuleShape, shapes_from_dict
from .emails import EmailMix, load_email_mix
from .resources_build import CAPABILITIES_FILE, GEO_DIR, NAME_SEX_COLUMN, NAME_SOURCE_COLUMN, NAME_WEIGHT_COLUMN
from .resources_build import NAMES_DIR, OCCUPATIONS_FILE, PHONES_FILE, SHAPES_FILE

SEX_ANY = "any"
CdfBySex = Mapping[str, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class GeoTable:
    """One country's postal rows, held as Arrow arrays and indexed positionally."""

    postcode: pa.Array
    city: pa.Array
    state: pa.Array

    def __len__(self) -> int:
        return len(self.postcode)

    def row(self, index: int) -> tuple[str, str, str]:
        position = index % len(self)
        return self.postcode[position].as_py(), self.city[position].as_py(), self.state[position].as_py()


def _cdf_by_sex(sexes: Sequence[str], weights: np.ndarray, *, any_rows_join: bool) -> CdfBySex:
    """Per sex, the row positions eligible and their normalized cumulative weights; `any` is the whole pool.

    With `any_rows_join`, rows recorded under `any` are eligible for every sex (a surname list with no
    per-sex forms); without it, a sex with no rows of its own falls back to the whole pool.
    """

    def normalised(selected: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(np.asarray(selected, dtype=np.float64))
        return cdf / cdf[-1]

    labels = np.asarray(sexes)
    all_positions = np.arange(len(labels))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {SEX_ANY: (all_positions, normalised(weights))}
    for sex in ("female", "male"):
        mask = labels == sex
        if any_rows_join:
            mask |= labels == SEX_ANY
        positions = all_positions[mask]
        if positions.size:
            out[sex] = (positions, normalised(weights[mask]))
    return out


def _draw(cdf_by_sex: CdfBySex, values: Sequence[str], sex: str, uniform: float) -> str:
    positions, cdf = cdf_by_sex.get(sex) or cdf_by_sex[SEX_ANY]
    return values[int(positions[min(int(np.searchsorted(cdf, uniform, side="right")), len(cdf) - 1)])]


@dataclass(frozen=True)
class NamePool:
    """One country's weighted name columns; the per-sex cumulative weights are materialized once per process."""

    given: pa.Array
    given_sex: pa.Array
    given_weight: pa.Array
    family: pa.Array
    family_sex: pa.Array
    family_weight: pa.Array
    given_source: str
    family_source: str

    @cached_property
    def given_values(self) -> Sequence[str]:
        return self.given.to_pylist()

    @cached_property
    def family_values(self) -> Sequence[str]:
        return self.family.to_pylist()

    @cached_property
    def _given_cdf_by_sex(self) -> CdfBySex:
        return _cdf_by_sex(self.given_sex.to_pylist(), self.given_weight.to_numpy(), any_rows_join=False)

    @cached_property
    def _family_cdf_by_sex(self) -> CdfBySex:
        return _cdf_by_sex(self.family_sex.to_pylist(), self.family_weight.to_numpy(), any_rows_join=True)

    def draw_given(self, sex: str, uniform: float) -> str:
        return _draw(self._given_cdf_by_sex, self.given_values, sex, uniform)

    def draw_family(self, sex: str, uniform: float) -> str:
        """Sex-conditioned where the pool records surname forms per sex (Polish `-ska` / `-ski`)."""
        return _draw(self._family_cdf_by_sex, self.family_values, sex, uniform)


class Resources:
    """Lazy, per-process readers over one pack directory; one pack per process, so the method caches cannot leak."""

    def __init__(self, pack_dir: Path) -> None:
        self.pack_dir = Path(pack_dir)
        if not self.pack_dir.exists():
            raise FileNotFoundError(
                f"no resource pack at {self.pack_dir}; "
                "run python -m src.datagen.commands.build_synth_profile_resources first"
            )

    def _json(self, name: str) -> dict:
        return json.loads((self.pack_dir / name).read_text(encoding="utf-8"))

    @lru_cache(maxsize=1)  # noqa: B019
    def capabilities(self) -> dict[str, dict]:
        return self._json(CAPABILITIES_FILE)

    @lru_cache(maxsize=1)  # noqa: B019
    def identifier_shapes(self) -> dict[str, ModuleShape]:
        return shapes_from_dict(self._json(SHAPES_FILE)) if (self.pack_dir / SHAPES_FILE).exists() else {}

    @lru_cache(maxsize=1)  # noqa: B019
    def email_mix(self) -> EmailMix:
        """The measured local-part distribution; a pack without it fails loudly rather than falling back."""
        return load_email_mix(self.pack_dir)

    @lru_cache(maxsize=1)  # noqa: B019
    def occupations(self) -> Sequence[str]:
        path = self.pack_dir / OCCUPATIONS_FILE
        return feather.read_table(path, memory_map=True).column("title").to_pylist() if path.exists() else ()

    @lru_cache(maxsize=1)  # noqa: B019
    def _phones(self) -> dict[str, list[str]]:
        return self._json(PHONES_FILE)

    def phone_prefixes(self, region: str) -> tuple[str, ...]:
        return tuple(self._phones().get(region, ()))

    @lru_cache(maxsize=None)  # noqa: B019
    def geo(self, region: str) -> GeoTable | None:
        """One country's postal table, or None when it has no usable rows."""
        path = self.pack_dir / GEO_DIR / f"{region}.feather"
        if not path.exists():
            return None
        table = feather.read_table(path, memory_map=True)
        return GeoTable(*(table.column(name).combine_chunks() for name in ("postcode", "city", "state")))

    @lru_cache(maxsize=None)  # noqa: B019
    def names(self, region: str) -> NamePool | None:
        tables = {}
        for kind in ("given", "family"):
            path = self.pack_dir / NAMES_DIR / f"{region}.{kind}.feather"
            if not path.exists():
                return None
            tables[kind] = feather.read_table(path, memory_map=True)
        for kind, table in tables.items():
            if NAME_WEIGHT_COLUMN not in table.column_names:
                raise ValueError(
                    f"{self.pack_dir / NAMES_DIR / f'{region}.{kind}.feather'} has no {NAME_WEIGHT_COLUMN!r} column: "
                    "the pack predates weighted name pools; "
                    "rebuild it with python -m src.datagen.commands.build_synth_profile_resources"
                )
        columns = [
            tables[kind].column(name).combine_chunks()
            for kind in ("given", "family")
            for name in (kind, NAME_SEX_COLUMN, NAME_WEIGHT_COLUMN)
        ]
        sources = [table.column(NAME_SOURCE_COLUMN)[0].as_py() if len(table) else "" for table in tables.values()]
        return NamePool(*columns, *sources)
