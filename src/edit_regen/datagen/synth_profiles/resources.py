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

from .emails import EMAIL_MIX_FILENAME as EMAIL_MIX_FILE  # noqa: F401
from .emails import EmailMix, load_email_mix
from .identifiers import ModuleShape, shapes_from_dict
from .resources_build import (
    CAPABILITIES_FILE,
    GEO_DIR,
    NAME_SEX_COLUMN,
    NAME_SOURCE_COLUMN,
    NAME_WEIGHT_COLUMN,
    NAMES_DIR,
    OCCUPATIONS_FILE,
    PHONES_FILE,
)

SHAPES_FILE = "identifier_shapes.json"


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
        return (
            self.postcode[position].as_py(),
            self.city[position].as_py(),
            self.state[position].as_py(),
        )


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
    def _given_cdf_by_sex(self) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
        return _cdf_by_sex(self.given_sex.to_pylist(), self.given_weight.to_numpy(), any_rows_join=False)

    @cached_property
    def _family_cdf_by_sex(self) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
        return _cdf_by_sex(self.family_sex.to_pylist(), self.family_weight.to_numpy(), any_rows_join=True)

    def draw_given(self, sex: str, uniform: float) -> str:
        positions, cdf = self._given_cdf_by_sex.get(sex) or self._given_cdf_by_sex[SEX_ANY]
        return self.given_values[int(positions[_locate(cdf, uniform)])]

    def draw_family(self, sex: str, uniform: float) -> str:
        """Sex-conditioned where the pool records surname forms per sex (Polish `-ska` / `-ski`)."""
        positions, cdf = self._family_cdf_by_sex.get(sex) or self._family_cdf_by_sex[SEX_ANY]
        return self.family_values[int(positions[_locate(cdf, uniform)])]


SEX_ANY = "any"


def _locate(cdf: np.ndarray, uniform: float) -> int:
    return min(int(np.searchsorted(cdf, uniform, side="right")), len(cdf) - 1)


def _cdf_by_sex(
    sexes: Sequence[str], weights: np.ndarray, *, any_rows_join: bool
) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
    """Per sex, the row positions eligible and their normalized cumulative weights; `any` is the whole pool.

    With `any_rows_join`, rows recorded under `any` are eligible for every sex (a surname list with no
    per-sex forms); without it, a sex with no rows of its own falls back to the whole pool.
    """
    labels = np.asarray(sexes)
    all_positions = np.arange(len(labels))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {SEX_ANY: (all_positions, _normalised_cdf(weights))}
    for sex in ("female", "male"):
        mask = labels == sex
        if any_rows_join:
            mask |= labels == SEX_ANY
        positions = all_positions[mask]
        if positions.size:
            out[sex] = (positions, _normalised_cdf(weights[mask]))
    return out


def _normalised_cdf(weights: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(np.asarray(weights, dtype=np.float64))
    return cdf / cdf[-1]


class Resources:
    """Lazy, per-process readers over one pack directory."""

    def __init__(self, pack_dir: Path) -> None:
        self.pack_dir = Path(pack_dir)
        if not self.pack_dir.exists():
            raise FileNotFoundError(
                f"no resource pack at {self.pack_dir}; run python -m src.edit_regen.datagen.commands.build_synth_profile_resources first"
            )
        self._geo: dict[str, GeoTable | None] = {}
        self._names: dict[str, NamePool | None] = {}

    @lru_cache(maxsize=1)  # noqa: B019 - one pack per process, so the cache cannot leak
    def _phones(self) -> dict[str, list[str]]:
        return json.loads((self.pack_dir / PHONES_FILE).read_text(encoding="utf-8"))

    @lru_cache(maxsize=1)  # noqa: B019
    def _capabilities(self) -> dict[str, dict]:
        return json.loads((self.pack_dir / CAPABILITIES_FILE).read_text(encoding="utf-8"))

    @lru_cache(maxsize=1)  # noqa: B019
    def _shapes(self) -> dict[str, ModuleShape]:
        path = self.pack_dir / SHAPES_FILE
        if not path.exists():
            return {}
        return shapes_from_dict(json.loads(path.read_text(encoding="utf-8")))

    @lru_cache(maxsize=1)  # noqa: B019
    def email_mix(self) -> EmailMix:
        """The measured local-part distribution; a pack without it fails loudly rather than falling back."""
        return load_email_mix(self.pack_dir)

    @lru_cache(maxsize=1)  # noqa: B019
    def occupations(self) -> Sequence[str]:
        path = self.pack_dir / OCCUPATIONS_FILE
        if not path.exists():
            return ()
        return feather.read_table(path, memory_map=True).column("title").to_pylist()

    def phone_prefixes(self, region: str) -> tuple[str, ...]:
        return tuple(self._phones().get(region, ()))

    def identifier_shapes(self) -> dict[str, ModuleShape]:
        return self._shapes()

    def capabilities(self) -> dict[str, dict]:
        return self._capabilities()

    def geo(self, region: str) -> GeoTable | None:
        """One country's postal table, or None when it has no usable rows."""
        if region not in self._geo:
            path = self.pack_dir / GEO_DIR / f"{region}.feather"
            if not path.exists():
                self._geo[region] = None
            else:
                table = feather.read_table(path, memory_map=True)
                self._geo[region] = GeoTable(
                    postcode=table.column("postcode").combine_chunks(),
                    city=table.column("city").combine_chunks(),
                    state=table.column("state").combine_chunks(),
                )
        return self._geo[region]

    def names(self, region: str) -> NamePool | None:
        if region not in self._names:
            given_path = self.pack_dir / NAMES_DIR / f"{region}.given.feather"
            family_path = self.pack_dir / NAMES_DIR / f"{region}.family.feather"
            if not given_path.exists() or not family_path.exists():
                self._names[region] = None
            else:
                given = feather.read_table(given_path, memory_map=True)
                family = feather.read_table(family_path, memory_map=True)
                for table, path in ((given, given_path), (family, family_path)):
                    if NAME_WEIGHT_COLUMN not in table.column_names:
                        raise ValueError(
                            f"{path} has no {NAME_WEIGHT_COLUMN!r} column: the pack predates weighted name pools; "
                            "rebuild it with python -m src.edit_regen.datagen.commands.build_synth_profile_resources"
                        )
                self._names[region] = NamePool(
                    given=given.column("given").combine_chunks(),
                    given_sex=given.column(NAME_SEX_COLUMN).combine_chunks(),
                    given_weight=given.column(NAME_WEIGHT_COLUMN).combine_chunks(),
                    family=family.column("family").combine_chunks(),
                    family_sex=family.column(NAME_SEX_COLUMN).combine_chunks(),
                    family_weight=family.column(NAME_WEIGHT_COLUMN).combine_chunks(),
                    given_source=given.column(NAME_SOURCE_COLUMN)[0].as_py() if len(given) else "",
                    family_source=family.column(NAME_SOURCE_COLUMN)[0].as_py() if len(family) else "",
                )
        return self._names[region]
