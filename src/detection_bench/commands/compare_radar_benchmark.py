"""The paper's masking evaluation for two scrubber runs only, to check that one matches the other.

    .venv/bin/python -m src.detection_bench.commands.compare_radar_benchmark \\
        --reference data/detection_bench/scrubbed/{benchmark}/documents.pii_radar.jsonl \\
        --candidate data/detection_bench/scrubbed/_cost_timing/{benchmark}/documents.pii_radar_packed.jsonl \\
        --out outputs/detection_bench/radar_packed_check/benchmark_masking.csv

It runs the same steps and settings as `notebooks/benchmark_eval.ipynb`
(`src/detection_bench/commands/_build_benchmark_eval_nb.py`):
each system scored on the kinds of personal data it claims to handle, PII-RADAR's gate read at copy threshold 0.7,
strict coverage, micro averages, and both systems scored on the same documents. Only the set of systems differs,
so the shared documents can differ slightly from the paper tables, which intersect over every system.

It reports span-level and token-level precision, recall and F1 per benchmark, and the "complete gold" pool
(Nemotron, 300k and REDACT summed, as in the paper tables' last column group).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.detection_bench.commands.eval_selection import evaluate_paths
from src.detection_bench.benchmarks import mask_coverage, replacement
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import split_scrubbed_stem

app = typer.Typer(add_completion=False)

BENCHMARK_FIELD = "{benchmark}"
# The notebook's settings (`src/detection_bench/commands/_build_benchmark_eval_nb.py`).
RADAR_COPY_THRESHOLD = 0.7
COVERAGE_MODE = "strict"
AVERAGING = "micro"
COMPLETE_GOLD_BENCHMARKS = ("nemotron_test", "pii_masking_300k_validation", "redact_full")
COMPLETE_GOLD = "complete gold (Nemotron + 300k + REDACT)"
LEVELS = ("span", "token")
MEASURES = ("precision", "recall", "f1")
# Count columns summed to pool benchmarks; the rates are then taken once, as in the paper's micro column.
COUNT_COLUMNS = {
    "span": ("span_tp", "span_fp", "span_full", "gold_span"),
    "token": ("token_tp", "token_fp", "token_full", "gold_token"),
}


def _rates(tp: float, fp: float, full: float, gold: float) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = full / gold
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _pooled(frame: pd.DataFrame, level: str) -> dict[str, float]:
    tp, fp, full, gold = (frame[column].sum() for column in COUNT_COLUMNS[level])
    return _rates(tp, fp, full, gold)


@app.command()
def main(
    reference: Annotated[str, typer.Option(help=f"Reference output path, with {BENCHMARK_FIELD} for the benchmark.")],
    candidate: Annotated[str, typer.Option(help=f"Candidate output path, with {BENCHMARK_FIELD} for the benchmark.")],
    out: Annotated[Path, typer.Option(help="Where the CSV of side-by-side scores goes.")],
    workers: Annotated[int, typer.Option(help="Files scored at once.")] = 8,
) -> None:
    """Score both runs as the paper notebook does and write one row per benchmark, level and measure."""
    if BENCHMARK_FIELD not in reference or BENCHMARK_FIELD not in candidate:
        raise typer.BadParameter(f"both paths need {BENCHMARK_FIELD}")
    paths = [Path(template.format(benchmark=b)) for template in (reference, candidate) for b in EVAL_BENCHMARK_NAMES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing outputs: {missing}")
    systems = sorted({split_scrubbed_stem(path)[1] for path in paths})
    if len(systems) != 2:
        raise ValueError(f"the two runs need two different scrubber tags, got {systems}")
    reference_system = split_scrubbed_stem(paths[0])[1]
    candidate_system = split_scrubbed_stem(paths[-1])[1]

    results = evaluate_paths(
        paths,
        workers=workers,
        mode="selection",
        copy_threshold=RADAR_COPY_THRESHOLD,
        supported_types_only=True,
        kinds=None,
        scoring_policy="mask_coverage",
    )
    population = replacement.verified_population(results, systems, include_estimated=True)
    shared, _diagnostics = replacement.full_population(
        results, systems, scope_policy="per_scrubber", population=population, include_estimated=True
    )
    shared = mask_coverage.with_mode_scores(shared, mode=COVERAGE_MODE, averaging=AVERAGING)

    # The pooled rates are summed from counts here; on one benchmark they must equal the notebook's own columns.
    for _, row in shared.iterrows():
        for level in LEVELS:
            own = _pooled(row.to_frame().T, level)
            notebook = {measure: row[f"{level}_{measure}_{AVERAGING}"] for measure in MEASURES}
            if any(abs(own[m] - notebook[m]) > 1e-9 for m in MEASURES):
                raise ValueError(f"pooling disagrees with the notebook on {row.benchmark} {row.scrubber} {level}")

    groups = [(b, [b]) for b in EVAL_BENCHMARK_NAMES] + [(COMPLETE_GOLD, list(COMPLETE_GOLD_BENCHMARKS))]
    rows = []
    for name, benchmarks in groups:
        part = shared[shared.benchmark.isin(benchmarks)]
        for level in LEVELS:
            scores = {system: _pooled(part[part.scrubber.eq(system)], level) for system in systems}
            rows += [
                {
                    "benchmark": name,
                    "level": level,
                    "measure": measure,
                    "reference": scores[reference_system][measure],
                    "candidate": scores[candidate_system][measure],
                    "candidate minus reference": scores[candidate_system][measure] - scores[reference_system][measure],
                    "documents": int(part[part.scrubber.eq(reference_system)].documents.sum()),
                }
                for measure in MEASURES
            ]
    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    shared.to_csv(out.with_name(f"{out.stem}_full_metrics.csv"), index=False)
    print(f"reference={reference_system} candidate={candidate_system}")
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(table)
    print(f"-> {out}")


if __name__ == "__main__":
    app()
