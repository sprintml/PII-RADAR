"""Strict-mode span and token P/R/F1 of every cached benchmark eval, per (benchmark, scrubber).

Read-only: files without a current cache are skipped rather than scored. Each result is narrowed to the kinds
its own scrubber claims inside `PII_KINDS`, the notebook's standing scope.
"""

from __future__ import annotations

from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import pandas as pd

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import kind_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, OUTPUTS_DIR, split_scrubbed_stem

OUT_DIR = OUTPUTS_DIR / "strict_eval"
SPAN_COLUMNS = ("recall_strict", "precision_strict", "f1_strict")
TOKEN_COLUMNS = ("token_recall", "token_precision", "token_f1")


def main() -> None:
    paths = [p for p in bench.benchmark_files() if bench.is_cached(p)]
    skipped = sorted(
        (p.parent.name, split_scrubbed_stem(p)[1]) for p in bench.benchmark_files() if not bench.is_cached(p)
    )
    print(f"{len(paths)} cached files; skipped (no current cache): {skipped or 'none'}")
    results = kind_scope.restrict_results_to_claimed(
        bench.evaluate_or_load_many(paths, workers=1, cache_dir=BENCHMARK_EVAL_DIR), PII_KINDS
    )
    frame = bench.file_frame(results, mode=bench.STRICT)
    # `gold_spans` and `pii_tokens` are the recall denominators, and each strict recall times its denominator is
    # exactly the hit count, so a consumer can pool these rows into micro averages without re-running the eval.
    columns = [
        "benchmark", "scrubber", "gold_spans", *SPAN_COLUMNS, "tp", "fp", "spills",
        *TOKEN_COLUMNS, "token_tp", "token_fp", "token_fn", "pii_tokens",
        "precision_source", "token_source",
    ]
    table = frame[columns].sort_values(["benchmark", "scrubber"]).reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "strict_by_file.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    print("\n=== strict, per (benchmark, scrubber) ===")
    print(table.round(3).to_string())

    means = (
        frame.groupby("scrubber")[[*SPAN_COLUMNS, *TOKEN_COLUMNS]]
        .mean()
        .join(frame.groupby("scrubber").size().rename("benchmarks"))
        .sort_values("f1_strict", ascending=False)
    )
    means.to_csv(OUT_DIR / "strict_by_scrubber.csv")
    print("\n=== strict, mean over the benchmarks each scrubber ran on ===")
    print(means.round(3).to_string())

    pivot_index = ["benchmark"]
    for level, cols in (("span", SPAN_COLUMNS), ("token", TOKEN_COLUMNS)):
        for column in cols:
            wide = frame.pivot_table(index=pivot_index, columns="scrubber", values=column)
            wide.to_csv(OUT_DIR / f"strict_{level}_{column}.csv")
    print(f"\nwrote {OUT_DIR}/strict_by_file.csv, strict_by_scrubber.csv and the per-metric pivots")


if __name__ == "__main__":
    main()
