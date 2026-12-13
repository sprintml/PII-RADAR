"""Gold values and surrogates behind the benchmark recall, per outcome, for the blind-MIA attacks on a rewriter's output.

One pass over a scrubbed benchmark file yields every gold span with its primary-track outcome: `missed` spans
are the false negatives (the value survives in the output), `full` spans the true positives (the value is
gone). For the rewriters the same pass also yields what stands in each judged span's place (`radar.
RadarAccumulator`): the `regenerated` surrogates are the generated values. Two attacks read these:

- **FN vs TP** asks whether the two gold populations are distinguishable by their strings alone, i.e.
  whether the scrubber's misses carry a fingerprint.
- **FN vs generated** asks whether a real value left in a rewritten document can be told from the
  surrogates around it, i.e. whether the generated values blend in with the leaks.

Every gold label is kept; the notebook tags the kinds a scrubber does not claim (`scope.in_scope`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pyarrow.parquet as pq

from ..blind_mia.attack import TEXT_FIELD
from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE
from ..common.paths import BENCHMARK_POPULATIONS_DIR, split_scrubbed_stem
from ..random_split.leak_metrics import ScrubbedFileAccumulator
from .eval import FULL, MISSED, SpanAccumulator, ThresholdResolver
from .gold_anchor import anchor_record_spans
from .radar import PLACEHOLDER, REGENERATED
from .registry import classify_benchmark_dir

# Gold labels with a tuned n-gram setting in `attack.VECTORIZER_PARAMS_BY_FIELD`; every other label attacks
# with the generic `TEXT_FIELD` setting.
VECTORIZER_FIELD_BY_LABEL = MappingProxyType(
    {
        "PERSON_NAME": FIELD_BY_PII_TYPE["NAME"],
        "EMAIL": FIELD_BY_PII_TYPE["EMAIL"],
        "PHONE": FIELD_BY_PII_TYPE["PHONE"],
        "CREDIT_CARD": FIELD_BY_PII_TYPE["CREDIT_CARD"],
        "IPV4": FIELD_BY_PII_TYPE["IP"],
        "IPV6": FIELD_BY_PII_TYPE["IP"],
    }
)

# The populations the attacks compare. Gold rows: `partial` spans belong to neither side. Surrogate rows: only
# `regenerated` spans carry a generated value; placeholders are stored but never a population.
FALSE_NEGATIVE = "fn"
TRUE_POSITIVE = "tp"
GENERATED = "gen"
POPULATION_BY_OUTCOME = MappingProxyType({MISSED: FALSE_NEGATIVE, FULL: TRUE_POSITIVE, REGENERATED: GENERATED})
POPULATIONS = (FALSE_NEGATIVE, TRUE_POSITIVE, GENERATED)
# Radar outcomes worth storing: the ones that put a surrogate string in the text.
STORED_SURROGATE_OUTCOMES = frozenset({REGENERATED, PLACEHOLDER})

# `value` is the gold value on gold rows and the surrogate on surrogate rows; `distance` (value vs surrogate,
# `radar.surrogate_distance`) is NaN on gold rows; `gold` is the replaced gold value on surrogate rows and None on
# gold rows, so a surrogate row is a `(gold, surrogate)` pair (the paired attack of `blind_mia.paired`).
GOLD_COLUMN = "gold"
COLUMNS = ("benchmark", "scrubber", "sample_id", "label", "field", "value", "outcome", "distance", GOLD_COLUMN)
FILE_SUFFIX = ".parquet"


def vectorizer_field(label: str) -> str:
    return VECTORIZER_FIELD_BY_LABEL.get(label, TEXT_FIELD)


def population_path(scrubbed_path: Path, out_dir: Path = BENCHMARK_POPULATIONS_DIR) -> Path:
    _, scrubber = split_scrubbed_stem(scrubbed_path)
    return out_dir / f"{scrubbed_path.parent.name}.{scrubber}{FILE_SUFFIX}"


def collect_span_populations(path: Path) -> pd.DataFrame:
    """Every gold span of one scrubbed benchmark file with its primary-track outcome, plus, for a rewriter,
    the surrogate of every regenerated or placeholder span."""
    path = Path(path)
    benchmark = path.parent.name
    if classify_benchmark_dir(benchmark) is None:
        raise ValueError(f"{path} is not under a benchmark directory")
    _, scrubber = split_scrubbed_stem(path)
    rows: list[dict[str, object]] = []

    def row(
        sample_id: str, label: str, value: str, outcome: str, distance: float, gold: str | None
    ) -> dict[str, object]:
        return {
            "benchmark": benchmark,
            "scrubber": scrubber,
            "sample_id": sample_id,
            "label": label,
            "field": vectorizer_field(label),
            "value": value,
            "outcome": outcome,
            "distance": distance,
            GOLD_COLUMN: gold,
        }

    def span_sink(sample_id: str, label: str, value: str, outcome: str) -> None:
        rows.append(row(sample_id, label, value, outcome, math.nan, None))

    def surrogate_sink(sample_id: str, label: str, value: str, outcome: str, surrogate: str, distance: float) -> None:
        if outcome in STORED_SURROGATE_OUTCOMES:
            rows.append(row(sample_id, label, surrogate, outcome, distance, value))

    record_accumulator = ScrubbedFileAccumulator(path, max_examples=0)
    span_accumulator = SpanAccumulator(
        benchmark, scrubber=scrubber, max_examples=0, span_sink=span_sink, surrogate_sink=surrogate_sink
    )
    for record in read_jsonl(path):
        view = record_accumulator.add(anchor_record_spans(record, benchmark))
        if view is not None:
            span_accumulator.add(view)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def extract_populations(scrubbed_path: Path, *, out_dir: Path = BENCHMARK_POPULATIONS_DIR, force: bool = False) -> Path:
    """Write the populations of one file as parquet; an existing file is reused unless `force`."""
    target = population_path(scrubbed_path, out_dir)
    if target.exists() and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    collect_span_populations(scrubbed_path).to_parquet(target, index=False)
    return target


def has_pairs(path: Path) -> bool:
    """Whether a population file was extracted with the `gold` column (read from the parquet schema, not the rows)."""
    return GOLD_COLUMN in pq.read_schema(path).names


def load_populations(
    paths: Iterable[Path], *, radar_threshold: float | ThresholdResolver | None = None
) -> pd.DataFrame:
    """Concatenate population files; only rows of a population survive, tagged in `population`.

    With `radar_threshold` (one number, or the calibrated `(benchmark, label) -> threshold` rule of
    `calibration.resolver`), a generated surrogate counts only when its distance to the gold value exceeds it, so
    template fills such as `Mary Jones -> Mary Smith` drop out and "generated" means what it means in the eval tables.
    """
    frames = [pd.read_parquet(path) for path in paths]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(COLUMNS))
    if GOLD_COLUMN not in frame:
        # A file extracted before the pair column existed: its surrogates have no gold value to pair with.
        frame[GOLD_COLUMN] = None
    frame = frame.loc[frame.outcome.isin(POPULATION_BY_OUTCOME)].copy()
    frame["population"] = frame.outcome.map(POPULATION_BY_OUTCOME)
    if radar_threshold is not None:
        keep = (frame.population != GENERATED) | (frame.distance > cutoffs(frame, radar_threshold))
        frame = frame.loc[keep].copy()
    return frame


def cutoffs(frame: pd.DataFrame, radar_threshold: float | ThresholdResolver) -> pd.Series | float:
    """The threshold per row of `frame`, resolved once per (benchmark, label)."""
    if not callable(radar_threshold):
        return radar_threshold
    keys = frame[["benchmark", "label"]].drop_duplicates()
    table = keys.assign(cutoff=[radar_threshold(b, l) for b, l in zip(keys.benchmark, keys.label)])
    resolved = frame[["benchmark", "label"]].merge(table, on=["benchmark", "label"], how="left").cutoff
    return resolved.set_axis(frame.index)


def attack_values(frame: pd.DataFrame, population: str, other: str) -> pd.Series:
    """Distinct values of one population, without the strings that also occur in the other population.

    A value the scrubber both missed and removed (in different documents), or a surrogate that is also a
    leaked value, carries no membership signal and would sit on both sides of the attack, so it is dropped.
    """
    values_by_population = {
        name: set(frame.loc[frame.population == name, "value"].astype(str).str.strip()) - {""}
        for name in (population, other)
    }
    kept = values_by_population[population] - values_by_population[other]
    return pd.Series(sorted(kept), dtype=object)


def attack_occurrences(frame: pd.DataFrame, population: str) -> pd.Series:
    """Every non-blank value of one population, one row per occurrence, in file order.

    The released-data reading of the attack: the attacker sees the scrubbed text as published, so a stock surrogate
    that the rewriter emitted five hundred times is five hundred rows, and a string that is a leak in one document
    and a surrogate in another keeps both rows with their own labels. Nothing is filtered or deduplicated.
    """
    values = frame.loc[frame.population == population, "value"].astype(str).str.strip()
    return values.loc[values != ""].reset_index(drop=True)
