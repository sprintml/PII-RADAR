"""Score two runs of a scrubber on the seven benchmarks and put their privacy numbers side by side.

    .venv/bin/python -m src.detection_bench.commands.compare_radar_outputs \\
        --reference data/detection_bench/scrubbed/{benchmark}/documents.pii_radar.jsonl \\
        --candidate data/detection_bench/scrubbed/_cost_timing/{benchmark}/documents.pii_radar_packed.jsonl \\
        --out outputs/detection_bench/radar_packed_check/pii_radar.csv

Made to check that packed batches (`src/detection_bench/pii_detect/radar_packing.py`) do not change PII-RADAR's quality. Both runs
are scored with `evaluate_benchmark_file`, the scorer behind the benchmark notebook. Per benchmark, and pooled
over all seven, it reports:

- leak rate: the share of gold personal-data values that can still be found in the output;
- fully replaced, partly replaced, missed: the share of gold spans in each state;
- clean documents: the share of documents with no leaked value;
- same output: the share of documents whose scrubbed text is identical in both runs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

import pandas as pd
import typer

from src.detection_bench.benchmarks.eval import evaluate_benchmark_file
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.jsonl import read_jsonl

app = typer.Typer(add_completion=False)

BENCHMARK_FIELD = "{benchmark}"
POOLED = "all seven"
TEXT_COLUMN = "text"
SCRUBBED_COLUMN = "scrubbed_text"
# `span_outcomes` keys are `<track>|<label>|<state>`; the value track asks whether the gold value survives.
VALUE_TRACK = "value"
SPAN_STATES = ("full", "partial", "missed")
STATE_NAMES = MappingProxyType({"full": "fully replaced", "partial": "partly replaced", "missed": "missed"})
LEAK_RATE = "leak rate"
CLEAN_DOCUMENTS = "clean documents"
SAME_OUTPUT = "same output"


def _counts(path: Path) -> Counter:
    """The raw counts behind every reported share, so benchmarks can be pooled by summing."""
    result = evaluate_benchmark_file(path)
    record_eval, span_eval = result["record_eval"], result["span_eval"]
    per_type = record_eval["per_type"].values()
    states = Counter(
        {
            state: sum(
                count
                for key, count in span_eval["span_outcomes"].items()
                if key.startswith(f"{VALUE_TRACK}|") and key.endswith(f"|{state}")
            )
            for state in SPAN_STATES
        }
    )
    return Counter(
        values=sum(entry["n"] for entry in per_type),
        leaked_values=sum(entry["value_leak"] for entry in per_type),
        documents=record_eval["records_with_gt"],
        clean_documents=record_eval["fully_clean_records"],
        spans=sum(states.values()),
        **states,
    )


def _same_output(reference: Path, candidate: Path) -> Counter:
    """How many documents get the identical scrubbed text; both files must hold the same documents in order."""
    pairs = list(zip(read_jsonl(reference), read_jsonl(candidate), strict=True))
    for left, right in pairs:
        if left[TEXT_COLUMN] != right[TEXT_COLUMN]:
            raise ValueError(f"{reference} and {candidate} do not hold the same documents in the same order")
    return Counter(
        compared=len(pairs), same=sum(left[SCRUBBED_COLUMN] == right[SCRUBBED_COLUMN] for left, right in pairs)
    )


def _shares(counts: Mapping[str, int]) -> dict[str, float]:
    return {
        LEAK_RATE: counts["leaked_values"] / counts["values"],
        **{STATE_NAMES[state]: counts[state] / counts["spans"] for state in SPAN_STATES},
        CLEAN_DOCUMENTS: counts["clean_documents"] / counts["documents"],
    }


@app.command()
def main(
    reference: Annotated[str, typer.Option(help=f"Reference output path, with {BENCHMARK_FIELD} for the benchmark.")],
    candidate: Annotated[str, typer.Option(help=f"Candidate output path, with {BENCHMARK_FIELD} for the benchmark.")],
    out: Annotated[Path, typer.Option(help="Where the CSV of side-by-side numbers goes.")],
    workers: Annotated[int, typer.Option(help="Files scored at once.")] = 8,
) -> None:
    """Score both runs on every benchmark and write one row per benchmark and measure."""
    if BENCHMARK_FIELD not in reference or BENCHMARK_FIELD not in candidate:
        raise typer.BadParameter(f"both paths need {BENCHMARK_FIELD}")
    pairs = {
        benchmark: (Path(reference.format(benchmark=benchmark)), Path(candidate.format(benchmark=benchmark)))
        for benchmark in EVAL_BENCHMARK_NAMES
    }
    missing = [str(path) for pair in pairs.values() for path in pair if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing outputs: {missing}")
    files = [path for pair in pairs.values() for path in pair]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts_by_file = dict(zip(files, pool.map(_counts, files), strict=True))
        same_by_benchmark = dict(zip(pairs, pool.map(_same_output, *zip(*pairs.values())), strict=True))

    rows = []
    totals = {"reference": Counter(), "candidate": Counter(), "same": Counter()}
    for benchmark, (reference_path, candidate_path) in pairs.items():
        totals["reference"].update(counts_by_file[reference_path])
        totals["candidate"].update(counts_by_file[candidate_path])
        totals["same"].update(same_by_benchmark[benchmark])
    groups = [
        (benchmark, counts_by_file[left], counts_by_file[right], same_by_benchmark[benchmark])
        for benchmark, (left, right) in pairs.items()
    ] + [(POOLED, totals["reference"], totals["candidate"], totals["same"])]
    for benchmark, left, right, same in groups:
        left_shares, right_shares = _shares(left), _shares(right)
        rows += [
            {
                "benchmark": benchmark,
                "measure": measure,
                "reference": left_shares[measure],
                "candidate": right_shares[measure],
                "candidate minus reference": right_shares[measure] - left_shares[measure],
            }
            for measure in left_shares
        ]
        rows.append({"benchmark": benchmark, "measure": SAME_OUTPUT, "candidate": same["same"] / same["compared"]})
        rows.append(
            {
                "benchmark": benchmark,
                "measure": "gold values",
                "reference": left["values"],
                "candidate": right["values"],
            }
        )
    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(table)
    print(f"-> {out}")


if __name__ == "__main__":
    app()
