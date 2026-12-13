"""Per-benchmark stranger null of the surrogate distance, and the regeneration threshold read off it.

`radar.RadarAccumulator` stores, per gold kind, how far each judged span's surrogate is from its value (normalized
Levenshtein over `radar.normalize`d strings). What distance means "regenerated" depends on the kind (two unrelated dates
share half their digits, two names almost nothing), so the threshold is read off the data. The **stranger null** of a
(benchmark, kind) cell is the distance between two random gold values of that kind in that benchmark: what a genuine
regeneration, drawn independently of the value, looks like. A surrogate is regenerated when it is farther from its
value than all but the closest 0.01 % of stranger pairs (`DEFAULT_QUANTILE`, `p0001`, the shared names of
`common.stranger_null`), so the rule misfiles a genuinely unrelated surrogate about never, without handing the cutoff to
the single closest pair of the draw (`p0`). The quantile names travel in the cache manifest.

Resolution per (benchmark, kind), with its `basis`:

- `benchmark`: the cell's own null, when the cell holds at least `MIN_DISTINCT` distinct gold values;
- `pooled`: the kind's null over every benchmark, when only the pool reaches `MIN_DISTINCT`;
- `categorical`: `eval.CHANGED_OR_NOT_THRESHOLD` (any change counts) when even the pool is too small (GENDER,
  BLOOD_TYPE: two strangers often share the value and a distance rule has no meaning).

Gold values come from the population parquets (`populations`); the null is cached under `BENCHMARK_CALIBRATION_DIR`
with a manifest over those files, so a changed or added file recomputes it.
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
from ..common.stranger_null import DEFAULT_NAME, NAMES, distance_quantiles
from .eval import CHANGED_OR_NOT_THRESHOLD, FULL, MISSED, ThresholdResolver, source_stamp
from .populations import FILE_SUFFIX
from .radar import DISTANCE_DECIMALS, normalize

MIN_DISTINCT = 100
N_PAIRS = 20_000
SEED = 0
QUANTILES = NAMES
DEFAULT_QUANTILE = DEFAULT_NAME
BASIS_BENCHMARK = "benchmark"
BASIS_POOLED = "pooled"
BASIS_CATEGORICAL = "categorical"
# `benchmark` value of the rows that pool a kind over every benchmark.
POOLED = "pooled"
GOLD_OUTCOMES = frozenset({MISSED, FULL})
GOLD_KEY = ("benchmark", "sample_id", "label", "value")
NULL_COLUMNS = ("benchmark", "label", "n_spans", "n_distinct", "n_pairs", *QUANTILES)
CACHE_FILENAME = "null.parquet"
MANIFEST_FILENAME = "manifest.json"
CALIBRATION_VERSION = 3

NullRow = Mapping[str, object]


def gold_pool(populations: pd.DataFrame) -> pd.DataFrame:
    """Gold values per (benchmark, sample_id, kind): the `missed` and `full` rows of the population files.

    A value repeated across the scrubbers of one benchmark counts once per document; blank values are dropped.
    Repeats across documents stay, so a stranger is another person.
    """
    gold = populations.loc[populations.outcome.isin(GOLD_OUTCOMES), list(GOLD_KEY)]
    gold = gold.loc[gold.value.astype(str).str.strip() != ""]
    return gold.drop_duplicates(list(GOLD_KEY)).reset_index(drop=True)


def null_distances(
    values: Sequence[str], label: str, *, rng: np.random.Generator, n_pairs: int = N_PAIRS
) -> np.ndarray:
    """Distances of `n_pairs` random pairs of `values`, drawn with their frequency and normalised like the
    surrogates, without the pairs whose normalised forms coincide (a stranger sharing the value is no stranger)."""
    normalised = np.array([normalize(str(value), label) for value in values], dtype=object)
    left = normalised[rng.integers(len(normalised), size=n_pairs)]
    right = normalised[rng.integers(len(normalised), size=n_pairs)]
    different = left != right
    if not different.any():
        return np.empty(0, dtype=float)
    return np.asarray(cpdist(left[different], right[different], scorer=Levenshtein.normalized_distance), dtype=float)


def _null_row(benchmark: str, label: str, values: Sequence[str], *, n_pairs: int) -> dict[str, object]:
    # Seeded per cell, so a cell's draw does not depend on which other cells are computed alongside it.
    digest = hashlib.sha256(f"{SEED}|{benchmark}|{label}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    distances = null_distances(values, label, rng=rng, n_pairs=n_pairs)
    return {
        "benchmark": benchmark,
        "label": label,
        "n_spans": len(values),
        "n_distinct": len(set(values)),
        "n_pairs": len(distances),
        **(distance_quantiles(distances) if len(distances) else dict.fromkeys(QUANTILES, math.nan)),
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
    for key, basis in (((benchmark, label), BASIS_BENCHMARK), ((POOLED, label), BASIS_POOLED)):
        row = row_by_key.get(key)
        if row is not None and int(row["n_distinct"]) >= MIN_DISTINCT and not math.isnan(float(row[quantile])):
            return round(float(row[quantile]), DISTANCE_DECIMALS), basis
    return CHANGED_OR_NOT_THRESHOLD, BASIS_CATEGORICAL


def resolver(null: pd.DataFrame, *, quantile: str = DEFAULT_QUANTILE) -> ThresholdResolver:
    """`(benchmark, label) -> threshold` over `null`, for `eval.file_frame`."""
    row_by_key = null.set_index(["benchmark", "label"]).to_dict("index")

    def threshold(benchmark: str, label: str) -> float:
        return resolve(row_by_key, benchmark, label, quantile)[0]  # type: ignore[arg-type]

    return threshold


# --- Cache over the population files ------------------------------------------------------------------------


def population_files(
    populations_dir: Path = BENCHMARK_POPULATIONS_DIR, *, benchmark: str | None = None
) -> list[Path]:
    """The population parquets, or those of one benchmark (`<benchmark>.<scrubber>.parquet`)."""
    stem = "*" if benchmark is None else f"{benchmark}.*"
    return sorted(Path(populations_dir).glob(f"{stem}{FILE_SUFFIX}"))


def load_gold(paths: Iterable[Path]) -> pd.DataFrame:
    """The gold pool over population files: `GOLD_KEY` rows, one per gold value per document.

    Each file is pooled on its own first (it holds one scrubber's copy of the benchmark's gold), then the copies from
    the different scrubbers collapse into one.
    """
    columns = [*GOLD_KEY, "outcome"]
    frames = [gold_pool(pd.read_parquet(Path(path), columns=columns)) for path in paths]
    pooled = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(GOLD_KEY))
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
    paths = population_files() if paths is None else sorted(Path(path) for path in paths)
    manifest = {
        "version": CALIBRATION_VERSION,
        "quantiles": list(QUANTILES),
        "min_distinct": MIN_DISTINCT,
        "n_pairs": N_PAIRS,
        "seed": SEED,
        "sources": [source_stamp(path) for path in paths],
    }
    cache_path, manifest_path = cache_dir / CACHE_FILENAME, cache_dir / MANIFEST_FILENAME
    fresh = (
        cache_path.exists()
        and manifest_path.exists()
        and json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    )
    if fresh and not force:
        return pd.read_parquet(cache_path)
    null = null_table(load_gold(paths))
    cache_dir.mkdir(parents=True, exist_ok=True)
    null.to_parquet(cache_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return null
