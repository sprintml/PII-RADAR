"""Gold values and surrogates behind the benchmark recall, per outcome, for the blind-MIA attacks on rewriter output.

One pass over a scrubbed benchmark file yields every gold span with its primary-track outcome: `missed` spans
are the false negatives (the value survives in the output), `full` spans the true positives (the value is
gone). For the rewriters the same pass also yields what stands in each judged span's place (`radar.
RadarAccumulator`): the `regenerated` surrogates are the generated values. Two attacks read these:

- **FN vs TP** asks whether the two gold populations are distinguishable by their strings alone, i.e.
  whether the scrubber's misses carry a fingerprint.
- **FN vs generated** asks whether a real value left in a rewritten document can be told from the
  surrogates around it, i.e. whether the generated values blend in with the leaks.

Every gold label is kept; the notebook tags the kinds a scrubber does not claim (`scope.claimed_kinds`).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE
from ..common.paths import BENCHMARK_POPULATIONS_DIR, split_scrubbed_stem
from ..random_split.leak_metrics import ScrubbedFileAccumulator
from .eval import SpanAccumulator
from .gold_anchor import anchor_record_spans
from .radar import PLACEHOLDER, REGENERATED
from .registry import classify_benchmark_dir

# Gold labels with a tuned n-gram setting of the blind-MIA attack (Das et al., 2024, arXiv:2406.16201); every other
# label attacks with the generic `TEXT_FIELD` setting (benchmark kinds such as URL, DATE or ADDRESS).
TEXT_FIELD = "text"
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

# Radar outcomes worth storing: the ones that put a surrogate string in the text.
STORED_SURROGATE_OUTCOMES = frozenset({REGENERATED, PLACEHOLDER})

# `value` is the gold value on gold rows and the surrogate on surrogate rows; `distance` (value vs surrogate,
# `radar.surrogate_distance`) is NaN on gold rows; `gold` is the replaced gold value on surrogate rows and None on
# gold rows, so a surrogate row is a `(gold, surrogate)` pair (the paired attack of `blind_mia.paired`).
GOLD_COLUMN = "gold"
COLUMNS = ("benchmark", "scrubber", "sample_id", "label", "field", "value", "outcome", "distance", GOLD_COLUMN)
FILE_SUFFIX = ".parquet"


def collect_span_populations(path: Path) -> pd.DataFrame:
    """Every gold span of one scrubbed benchmark file with its primary-track outcome, plus, for a rewriter,
    the surrogate of every regenerated or placeholder span."""
    path = Path(path)
    benchmark = path.parent.name
    if classify_benchmark_dir(benchmark) is None:
        raise ValueError(f"{path} is not under a benchmark directory")
    _, scrubber = split_scrubbed_stem(path)
    rows: list[tuple] = []

    def span_sink(sample_id: str, label: str, value: str, outcome: str) -> None:
        rows.append((sample_id, label, value, outcome, math.nan, None))

    def surrogate_sink(sample_id: str, label: str, value: str, outcome: str, surrogate: str, distance: float) -> None:
        if outcome in STORED_SURROGATE_OUTCOMES:
            rows.append((sample_id, label, surrogate, outcome, distance, value))

    record_accumulator = ScrubbedFileAccumulator(path, max_examples=0)
    span_accumulator = SpanAccumulator(
        benchmark, scrubber=scrubber, max_examples=0, span_sink=span_sink, surrogate_sink=surrogate_sink
    )
    for record in read_jsonl(path):
        view = record_accumulator.add(anchor_record_spans(record, benchmark))
        if view is not None:
            span_accumulator.add(view)
    return pd.DataFrame(
        [
            (benchmark, scrubber, sample_id, label, VECTORIZER_FIELD_BY_LABEL.get(label, TEXT_FIELD), *rest)
            for sample_id, label, *rest in rows
        ],
        columns=list(COLUMNS),
    )


def extract_populations(scrubbed_path: Path, *, out_dir: Path = BENCHMARK_POPULATIONS_DIR, force: bool = False) -> Path:
    """Write the populations of one file as parquet; an existing file is reused unless `force`."""
    _, scrubber = split_scrubbed_stem(scrubbed_path)
    target = out_dir / f"{scrubbed_path.parent.name}.{scrubber}{FILE_SUFFIX}"
    if target.exists() and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    collect_span_populations(scrubbed_path).to_parquet(target, index=False)
    return target
