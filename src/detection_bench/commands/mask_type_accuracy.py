"""Table: how often a typed masker writes the right PII type on the spans it finds.

A typed masker replaces each detected span with a tag such as `[MASKED_PERSON]`. A "detect, then replace" pipeline
picks the fake value from that tag, so a wrong tag gives a wrong kind of fake value (a phone number where a card
number stood). For each masker and benchmark this script reads the cached span evaluation
(`src/detection_bench/benchmarks/eval.py`) and reports, per gold PII span of the project's identifier kinds (`PII_KINDS`):

- lenient type accuracy: of the gold spans the masker touched, the share whose main tag fits the gold type
  (`labels.is_equivalent`). This map is generous: LOCATION fits a street, a city and a zip code alike.
- exact type accuracy: the same, but the tag must also point to one kind only, so a replacer knows what fake value
  to write. LOCATION on a city fails here (it could be a street or a zip code); PERSON on a name passes.
- found with exact type: of all gold spans, the share that are touched and carry an exact tag. This is the share a
  "detect, then replace" pipeline can replace with the right kind of fake value.

The cache files are keyed by file path and modification time. The scrubbed files can be moved to another disk without
changing their content, so a cache is accepted when its recorded file size equals the current file size.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import typer

from src.detection_bench.benchmarks.eval import (
    ALIGNED_TRACK,
    CACHE_RESULT_KEY,
    MISSED,
    OUTCOMES,
    benchmark_files,
    cache_path_for,
    join_key,
    split_key,
)
from src.detection_bench.benchmarks.labels import GT_KIND_BY_MASK_LABEL, PII_KINDS, is_equivalent
from src.detection_bench.benchmarks.mask_coverage import BENCHMARK_HEADS
from src.detection_bench.benchmarks.structural_checks import VERIFIABLE_KINDS
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES

# Maskers whose output tags carry a PII type (checked on their scrubbed text), with readable names. The masking runs
# of OpenPipe, Perplexity and the two LLMs are left out of `FANCY_NAMES` on purpose (the tables there show their
# replacing runs), so the names live here.
MASKER_NAMES = MappingProxyType(
    {
        "presidio_t07": FANCY_NAMES["presidio_t07"],
        "piiranha": FANCY_NAMES["piiranha"],
        "privacy_filter": FANCY_NAMES["privacy_filter"],
        "openpipe": "OpenPipe",
        "pplx": "Perplexity PII Masking",
        "gemma4_e4b": FANCY_NAMES["gemma4_e4b_replace"],
        "qwen38_27b": FANCY_NAMES["qwen38_27b_replace"],
    }
)
TYPED_MASKERS = tuple(MASKER_NAMES)
BENCHMARK_ORDER = (
    "nemotron_test",
    "pii_masking_300k_validation",
    "redact_full",
    "spy_legal",
    "spy_medical",
    "privasis_zero_vanilla",
    "privasis_zero_hard",
)
OUT_DIR = OUTPUTS_DIR / "mask_type_accuracy"
# The 9 kinds with format rules, the same kinds the validity of the rewriters' fake values is graded on.
VERIFIABLE_OUT_DIR = OUTPUTS_DIR / "mask_type_accuracy_verifiable_kinds"
POOLED_HEAD = "All benchmarks"
# Kinds whose fake values are told apart by the value's own shape, so one tag for both still says what to write.
SAME_KIND = MappingProxyType({"IPV6": "IPV4"})
COUNT_COLUMNS = ("gold_spans", "touched_spans", "fitting_type_spans", "exact_type_spans")
RATES = MappingProxyType(
    {
        "lenient_type_accuracy": ("fitting_type_spans", "touched_spans"),
        "exact_type_accuracy": ("exact_type_spans", "touched_spans"),
        "found_with_exact_type": ("exact_type_spans", "gold_spans"),
    }
)


def is_exact(tag: str, gold_label: str, kinds: Sequence[str]) -> bool:
    """Whether the tag fits the gold type and points to a single one of the given kinds."""
    pointed = {SAME_KIND.get(kind, kind) for kind in GT_KIND_BY_MASK_LABEL.get(tag, ()) if kind in kinds}
    return is_equivalent(tag, gold_label) and len(pointed) == 1


def with_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """The counts plus every rate in `RATES`."""
    return counts.assign(**{rate: counts[num] / counts[den] for rate, (num, den) in RATES.items()})


def load_result(scrubbed_path: Path) -> dict:
    """The cached span evaluation of one scrubbed file; fails when the cache is missing or the file changed."""
    cache_path = cache_path_for(scrubbed_path, BENCHMARK_EVAL_DIR)
    if not cache_path.exists():
        raise FileNotFoundError(f"No eval cache for {scrubbed_path}: run the benchmark eval first")
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    cached_size = payload["source"]["size"]
    current_size = scrubbed_path.stat().st_size
    if cached_size != current_size:
        raise ValueError(f"{scrubbed_path} changed since its eval ({cached_size} vs {current_size} bytes)")
    return payload[CACHE_RESULT_KEY]


def span_counts(span_eval: Mapping[str, Mapping[str, int]], kinds: Sequence[str]) -> dict[str, int]:
    """Gold spans, touched gold spans, and touched spans with a fitting tag and with an exact tag."""
    gold = sum(
        span_eval["span_outcomes"].get(join_key(ALIGNED_TRACK, kind, outcome), 0)
        for kind in kinds
        for outcome in OUTCOMES
    )
    missed = sum(span_eval["span_outcomes"].get(join_key(ALIGNED_TRACK, kind, MISSED), 0) for kind in kinds)
    confusion = [
        (gold_label, tag, count)
        for key, count in span_eval["gold_confusion"].items()
        for gold_label, tag in [split_key(key)]
        if gold_label in kinds
    ]
    touched = sum(count for _, _, count in confusion)
    if touched != gold - missed:
        raise ValueError(f"Touched spans {touched} differ from gold minus missed {gold - missed}")
    return {
        "gold_spans": gold,
        "touched_spans": touched,
        "fitting_type_spans": sum(count for g, tag, count in confusion if is_equivalent(tag, g)),
        "exact_type_spans": sum(count for g, tag, count in confusion if is_exact(tag, g, kinds)),
    }


def build_frame(kinds: Sequence[str]) -> pd.DataFrame:
    """One row per (masker, benchmark) with the counts and both rates."""
    paths = [p for p in benchmark_files() if split_scrubbed_stem(p)[1] in TYPED_MASKERS]
    rows = [
        {
            "masker": split_scrubbed_stem(p)[1],
            "benchmark": p.parent.name,
            **span_counts(load_result(p)["span_eval"], kinds),
        }
        for p in paths
    ]
    frame = pd.DataFrame(rows)
    missing = {(m, b) for m in TYPED_MASKERS for b in BENCHMARK_ORDER} - set(zip(frame.masker, frame.benchmark))
    if missing:
        raise FileNotFoundError(f"Missing scrubbed runs: {sorted(missing)}")
    return with_rates(frame)


def pooled(frame: pd.DataFrame) -> pd.DataFrame:
    """Every benchmark's spans summed per masker, rates taken after the sum."""
    return with_rates(frame.groupby("masker")[list(COUNT_COLUMNS)].sum().reset_index().assign(benchmark="all"))


def wide_table(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Maskers as rows, benchmarks (and the pooled column) as columns, values in percent."""
    order = [*BENCHMARK_ORDER, "all"]
    table = frame.pivot(index="masker", columns="benchmark", values=metric).loc[list(TYPED_MASKERS), order] * 100
    return table.rename(index=MASKER_NAMES, columns={**BENCHMARK_HEADS, "all": POOLED_HEAD})


def main(
    verifiable_only: bool = typer.Option(
        False, help="Count only the 9 kinds with format rules, as the validity table does, and write to their folder."
    ),
) -> None:
    """Write the long CSV and one wide CSV and LaTeX table per rate."""
    kinds, out_dir = (VERIFIABLE_KINDS, VERIFIABLE_OUT_DIR) if verifiable_only else (PII_KINDS, OUT_DIR)
    frame = build_frame(kinds)
    long = pd.concat([frame, pooled(frame)], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "mask_type_accuracy_counts.csv", index=False)
    for metric in RATES:
        table = wide_table(long, metric)
        table.round(1).to_csv(out_dir / f"{metric}.csv")
        table.to_latex(out_dir / f"{metric}.tex", float_format="%.1f")
        print(f"\n{metric} (%)\n{table.round(1).to_string()}")
    print(f"\nWrote {out_dir.absolute()}")


if __name__ == "__main__":
    typer.run(main)
