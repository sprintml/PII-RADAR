"""Per-benchmark stranger null of the surrogate distance, and the regeneration threshold read off it.

`radar.RadarAccumulator` stores, per gold kind, how far each judged span's surrogate is from its value (normalized
Levenshtein over `radar.normalize`d strings). Whether a given distance means "regenerated" depends on the kind: two
unrelated dates share half their digits, two unrelated names almost nothing, two blood types are often identical. So
the threshold is read off the data. The **stranger null** of a (benchmark, kind) cell is the distance between two
random gold values of that kind in that benchmark, i.e. between one person's value and another person's; a surrogate
is regenerated when it is farther from its value than all but the closest 0.01 % of stranger pairs
(`DEFAULT_QUANTILE`, `p0001`, since 2026-09-15; `p001` before).

The null is a **random control**: it is the distance one gets when the two strings have nothing to do with each
other, which is exactly what a genuine regeneration looks like. A surrogate drawn independently of the value lands
somewhere in that distribution, so a cutoff at the median would file half of the genuinely regenerated surrogates as
kept, purely because they happened to land close. The cutoff is read at the 0.01st percentile instead: only the
closest 0.01 % of the control -- the by-luck near-collisions, the two dates a week apart -- fall below it, so the
rule misses a genuinely unrelated surrogate 0.01 % of the time by construction, about zero, without handing the
cutoff to the single closest pair of the draw (`p0`, a seed artefact). The cutoff names are the shared set of
`common.stranger_null`, where a name is that pass rate: `p0001` is the same 0.01 % in `extraction.calibration`,
read there off the unseen-target control (masked targets and non-member documents) because that analysis has one;
this one has no rewriter output for a value the rewriter never saw, so the stranger null stands in.
`SENSITIVITY_QUANTILES` brackets the choice: `p0` (the closest pair), `p001` (the 0.1 % headline from 2026-09-13
to 2026-09-15) and `p01` (a 1 % floor). The names travel in the cache manifest, so changing them recomputes the null.

Resolution per (benchmark, kind), the `basis` tag travelling with every threshold:

- `benchmark`: the cell's own null, when the cell holds at least `MIN_DISTINCT` distinct gold values;
- `pooled`: the kind's null over every benchmark, when only the pool reaches `MIN_DISTINCT`;
- `categorical`: `eval.CHANGED_OR_NOT_THRESHOLD` (any change counts) when even the pool is too small. For a kind with
  a few dozen values (GENDER, BLOOD_TYPE) two strangers often share the value and a distance rule has no meaning.

Gold values come from the population parquets (`populations`), which hold every gold span of every evaluated file; the
null is cached under `BENCHMARK_CALIBRATION_DIR` with a manifest over those files, so a changed or added file recomputes
it (seconds). Only the read-time rule moves: the stored distance histograms are untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cpdist

from ..common.paths import BENCHMARK_CALIBRATION_DIR, BENCHMARK_POPULATIONS_DIR
from ..common.stranger_null import (
    DEFAULT_NAME,
    NAMES,
    PASS_RATE_BY_NAME,
    SENSITIVITY_NAMES,
    distance_quantiles,
)
from .eval import (
    CHANGED_OR_NOT_THRESHOLD,
    FULL,
    MISSED,
    ThresholdResolver,
    source_stamp,
)
from .populations import FILE_SUFFIX
from .radar import DISTANCE_DECIMALS, normalize

# A cell (or the pool) needs this many distinct gold values before its null is trusted; below it two strangers share
# the value too often for a distance quantile to mean anything.
MIN_DISTINCT = 100
N_PAIRS = 20_000
SEED = 0
# The cutoff names are shared with `extraction.calibration` (`common.stranger_null`): a name is the share of stranger
# pairs the cutoff lets pass as copies. On a distance null that share is the quantile itself.
QUANTILE_BY_NAME = PASS_RATE_BY_NAME
QUANTILES = NAMES
DEFAULT_QUANTILE = DEFAULT_NAME
SENSITIVITY_QUANTILES = SENSITIVITY_NAMES
BASIS_BENCHMARK = "benchmark"
BASIS_POOLED = "pooled"
BASIS_CATEGORICAL = "categorical"
BASES = (BASIS_BENCHMARK, BASIS_POOLED, BASIS_CATEGORICAL)
# `benchmark` value of the rows that pool a kind over every benchmark.
POOLED = "pooled"
GOLD_OUTCOMES = frozenset({MISSED, FULL})
GOLD_KEY = ("benchmark", "sample_id", "label", "value")
POPULATION_COLUMNS = (*GOLD_KEY, "outcome")
NULL_COLUMNS = ("benchmark", "label", "n_spans", "n_distinct", "n_pairs", *QUANTILES)
THRESHOLD_COLUMNS = ("benchmark", "label", "threshold", "basis", "n_distinct")
# One stranger pair of `null_pairs`: both sides normalised, and their distance.
PAIR_COLUMNS = ("left", "right", "distance")
# Columns `attach_thresholds` adds; the eval frames already carry a `threshold` (Presidio's), hence the prefix.
RADAR_THRESHOLD, BASIS = "radar_threshold", "basis"
CACHE_FILENAME = "null.parquet"
MANIFEST_FILENAME = "manifest.json"
CALIBRATION_VERSION = 3

NullRow = Mapping[str, object]


def gold_pool(populations: pd.DataFrame) -> pd.DataFrame:
    """Gold values per (benchmark, sample_id, kind): the `missed` and `full` rows of the population files.

    A value repeated across the scrubbers of one benchmark (every scrubber's file lists the same gold spans) counts
    once per document; blank values are dropped. Repeats across documents stay, so a stranger is another person.
    """
    gold = populations.loc[populations.outcome.isin(GOLD_OUTCOMES), list(GOLD_KEY)]
    gold = gold.loc[gold.value.astype(str).str.strip() != ""]
    return gold.drop_duplicates(list(GOLD_KEY)).reset_index(drop=True)


def _cell_rng(benchmark: str, label: str) -> np.random.Generator:
    """Seeded per cell, so a cell's draw does not depend on which other cells are computed alongside it."""
    digest = hashlib.sha256(f"{SEED}|{benchmark}|{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _stranger_pairs(
    values: Sequence[str],
    label: str,
    *,
    rng: np.random.Generator,
    n_pairs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """`n_pairs` random pairs of `values`, drawn with their frequency and normalised like the surrogates are, without
    the pairs whose normalised forms coincide (a stranger sharing the value is no stranger).
    """
    normalised = np.array(
        [normalize(str(value), label) for value in values], dtype=object
    )
    left = normalised[rng.integers(len(normalised), size=n_pairs)]
    right = normalised[rng.integers(len(normalised), size=n_pairs)]
    different = left != right
    return left[different], right[different]


def _pair_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if not len(left):
        return np.empty(0, dtype=float)
    return np.asarray(
        cpdist(left, right, scorer=Levenshtein.normalized_distance), dtype=float
    )


def null_distances(
    values: Sequence[str],
    label: str,
    *,
    rng: np.random.Generator,
    n_pairs: int = N_PAIRS,
) -> np.ndarray:
    """Distances of the stranger pairs of `values` (see `_stranger_pairs`)."""
    return _pair_distances(*_stranger_pairs(values, label, rng=rng, n_pairs=n_pairs))


def null_pairs(
    gold: pd.DataFrame, benchmark: str, label: str, *, n_pairs: int = N_PAIRS
) -> pd.DataFrame:
    """The stranger pairs behind one cell of the null table, `PAIR_COLUMNS`, in the order they were drawn.

    Same seed and draw as `null_table`, so the quantiles of `distance` are the cell's stored quantiles; `benchmark`
    may be `POOLED`. For the notebook's walk-through of the rule.
    """
    cell = gold if benchmark == POOLED else gold.loc[gold.benchmark == benchmark]
    values = cell.loc[cell.label == label].value.tolist()
    if not values:
        raise ValueError(f"no gold values for ({benchmark}, {label})")
    left, right = _stranger_pairs(
        values, label, rng=_cell_rng(benchmark, label), n_pairs=n_pairs
    )
    return pd.DataFrame(
        {"left": left, "right": right, "distance": _pair_distances(left, right)},
        columns=list(PAIR_COLUMNS),
    )


def _null_row(
    benchmark: str, label: str, values: Sequence[str], *, n_pairs: int
) -> dict[str, object]:
    distances = null_distances(
        values, label, rng=_cell_rng(benchmark, label), n_pairs=n_pairs
    )
    quantiles = (
        distance_quantiles(distances)
        if len(distances)
        else dict.fromkeys(QUANTILES, math.nan)
    )
    return {
        "benchmark": benchmark,
        "label": label,
        "n_spans": len(values),
        "n_distinct": len(set(values)),
        "n_pairs": len(distances),
        **quantiles,
    }


def null_table(gold: pd.DataFrame, *, n_pairs: int = N_PAIRS) -> pd.DataFrame:
    """The stranger null per (benchmark, kind) and, under `POOLED`, per kind over every benchmark."""
    rows = [
        _null_row(benchmark, label, group.value.tolist(), n_pairs=n_pairs)
        for (benchmark, label), group in gold.groupby(["benchmark", "label"], sort=True)
    ]
    rows += [
        _null_row(POOLED, label, group.value.tolist(), n_pairs=n_pairs)
        for label, group in gold.groupby("label", sort=True)
    ]
    return pd.DataFrame(rows, columns=list(NULL_COLUMNS))


def _rows_by_key(null: pd.DataFrame) -> dict[tuple[str, str], NullRow]:
    return null.set_index(["benchmark", "label"]).to_dict("index")  # type: ignore[return-value]


def _trusted(row: NullRow | None, quantile: str) -> bool:
    return (
        row is not None
        and int(row["n_distinct"]) >= MIN_DISTINCT
        and not math.isnan(float(row[quantile]))
    )


def resolve(
    row_by_key: Mapping[tuple[str, str], NullRow],
    benchmark: str,
    label: str,
    quantile: str,
) -> tuple[float, str]:
    """`(threshold, basis)` of one cell: its own null, else the kind's pooled null, else changed-or-not.

    The threshold is rounded to the histogram's `DISTANCE_DECIMALS`, so the number reported is the one the bins are
    compared against.
    """
    own = row_by_key.get((benchmark, label))
    if _trusted(own, quantile):
        return round(float(own[quantile]), DISTANCE_DECIMALS), BASIS_BENCHMARK  # type: ignore[index]
    pooled = row_by_key.get((POOLED, label))
    if _trusted(pooled, quantile):
        return round(float(pooled[quantile]), DISTANCE_DECIMALS), BASIS_POOLED  # type: ignore[index]
    return CHANGED_OR_NOT_THRESHOLD, BASIS_CATEGORICAL


def resolver(
    null: pd.DataFrame, *, quantile: str = DEFAULT_QUANTILE
) -> ThresholdResolver:
    """`(benchmark, label) -> threshold` over `null`, for `eval.file_frame` and `populations.load_populations`."""
    row_by_key = _rows_by_key(null)

    def threshold(benchmark: str, label: str) -> float:
        return resolve(row_by_key, benchmark, label, quantile)[0]

    return threshold


def threshold_frame(
    null: pd.DataFrame, *, quantile: str = DEFAULT_QUANTILE
) -> pd.DataFrame:
    """One row per (benchmark, kind) cell of `null`: the threshold at `quantile`, its `basis` and the cell's support."""
    row_by_key = _rows_by_key(null)
    cells = null.loc[null.benchmark != POOLED]
    rows = [
        {
            "benchmark": row.benchmark,
            "label": row.label,
            **dict(
                zip(
                    ("threshold", "basis"),
                    resolve(row_by_key, row.benchmark, row.label, quantile),
                )
            ),
            "n_distinct": row.n_distinct,
        }
        for row in cells.itertuples(index=False)
    ]
    return pd.DataFrame(rows, columns=list(THRESHOLD_COLUMNS))


def attach_thresholds(
    frame: pd.DataFrame, null: pd.DataFrame, *, quantile: str = DEFAULT_QUANTILE
) -> pd.DataFrame:
    """`frame` (with `benchmark` and `label` columns) plus `RADAR_THRESHOLD` and `BASIS`, resolved per (benchmark, label)."""
    row_by_key = _rows_by_key(null)
    keys = frame[["benchmark", "label"]].drop_duplicates()
    table = pd.DataFrame(
        [
            (benchmark, label, *resolve(row_by_key, benchmark, label, quantile))
            for benchmark, label in zip(keys.benchmark, keys.label)
        ],
        columns=["benchmark", "label", RADAR_THRESHOLD, BASIS],
    )
    return frame.merge(table, on=["benchmark", "label"], how="left")


# --- Cache over the population files ------------------------------------------------------------------------


def population_files(
    populations_dir: Path = BENCHMARK_POPULATIONS_DIR, *, benchmark: str | None = None
) -> list[Path]:
    """The population parquets, or those of one benchmark (`<benchmark>.<scrubber>.parquet`)."""
    stem = "*" if benchmark is None else f"{benchmark}.*"
    return sorted(Path(populations_dir).glob(f"{stem}{FILE_SUFFIX}"))


def _manifest(paths: Sequence[Path]) -> dict[str, object]:
    return {
        "version": CALIBRATION_VERSION,
        "quantiles": list(QUANTILES),
        "min_distinct": MIN_DISTINCT,
        "n_pairs": N_PAIRS,
        "seed": SEED,
        "sources": [source_stamp(path) for path in paths],
    }


def _read_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_gold(path: Path) -> pd.DataFrame:
    return gold_pool(pd.read_parquet(path, columns=list(POPULATION_COLUMNS)))


def load_gold(paths: Iterable[Path]) -> pd.DataFrame:
    """The gold pool over population files: `GOLD_KEY` rows, one per gold value per document.

    Each file is pooled on its own first (it holds one scrubber's copy of the benchmark's gold), then the copies from
    the different scrubbers collapse into one.
    """
    frames = [_read_gold(Path(path)) for path in paths]
    pooled = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(GOLD_KEY))
    )
    return pooled.drop_duplicates(list(GOLD_KEY)).reset_index(drop=True)


def load_null(
    paths: Iterable[Path] | None = None,
    *,
    cache_dir: Path = BENCHMARK_CALIBRATION_DIR,
    force: bool = False,
) -> pd.DataFrame:
    """The null table over the population files (all of `BENCHMARK_POPULATIONS_DIR` by default), cached.

    Recomputed when a population file was added, removed or rewritten, when the constants changed, or with `force`.
    """
    paths = (
        population_files() if paths is None else sorted(Path(path) for path in paths)
    )
    manifest = _manifest(paths)
    cache_path, manifest_path = (
        cache_dir / CACHE_FILENAME,
        cache_dir / MANIFEST_FILENAME,
    )
    fresh = (
        cache_path.exists()
        and manifest_path.exists()
        and _read_manifest(manifest_path) == manifest
    )
    if fresh and not force:
        return pd.read_parquet(cache_path)
    null = null_table(load_gold(paths))
    cache_dir.mkdir(parents=True, exist_ok=True)
    null.to_parquet(cache_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return null
