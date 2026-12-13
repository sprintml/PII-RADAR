"""Score the prompt ablation: each prompted LLM on its guided prompt against the same model on the generic prompt.

Pairs are `gemma4_e4b` / `gemma4_e4b_generic` and `qwen38_27b` / `qwen38_27b_generic`. Every output goes through the
benchmark eval's mask-coverage scoring (`benchmarks.selection.evaluate_file`) with an explicit kind scope, the eval's
PII kinds, which is what both prompts claim. The cache has its own directory and the generic outputs live under
`data/detection_bench/ablations/` (files or symlinks), so neither the main eval caches nor the notebooks' system lists see the
ablation. The guided rows are the control: they must reproduce the main masking table count for count, else the
script stops. Pooled rows are micro over the complete-gold benchmarks (counts summed), as in the notebook.

    python -m src.detection_bench.commands.eval_prompt_ablation --model gemma4_e4b --model qwen38_27b --workers 14
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import MappingProxyType

from src.detection_bench.common.env import load_project_env

load_project_env()

import pandas as pd
import typer

from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.mask_coverage import POOLED_COUNTS
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES, SINGLE_PERSON_BENCHMARKS
from src.detection_bench.benchmarks.selection import evaluate_file, summary_frame
from src.detection_bench.common.paths import DATA_DIR, EVAL_DIR, OUTPUTS_DIR, SCRUBBED_DIR
from src.detection_bench.pii_detect.prompted_llm import ENTITIES_COLUMN, STATUS_COLUMN

GENERIC_TAG_BY_MODEL: Mapping[str, str] = MappingProxyType(
    {"gemma4_e4b": "gemma4_e4b_generic", "qwen38_27b": "qwen38_27b_generic"}
)
DEFAULT_MODEL = "gemma4_e4b"
ABLATION_ROOT = DATA_DIR / "ablations" / "prompt_generic"
CACHE_DIR = EVAL_DIR / "ablations" / "prompt_generic"
OUT_DIR = OUTPUTS_DIR / "ablations" / "prompt_generic"
MAIN_METRICS_CSV = OUTPUTS_DIR / "benchmark_masking_metrics_own_evidence_0.9.csv"
COMPLETE_GOLD_BENCHMARKS = tuple(name for name in EVAL_BENCHMARK_NAMES if name not in SINGLE_PERSON_BENCHMARKS)
LEVELS = ("token", "span")
TOP_TYPES = 30

app = typer.Typer(add_completion=False)


def output_path(tag: str, benchmark: str) -> Path:
    """The masker output of `tag` on `benchmark`: guided runs in the main tree, the generic ones under the ablation."""
    root = ABLATION_ROOT if tag in GENERIC_TAG_BY_MODEL.values() else SCRUBBED_DIR
    return root / benchmark / f"documents.{tag}.jsonl"


def micro_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Precision, strict recall and F1 per level from summed counts, one row per index entry of `counts`."""
    columns: dict[str, pd.Series] = {}
    for level in LEVELS:
        precision = counts[f"{level}_tp"] / (counts[f"{level}_tp"] + counts[f"{level}_fp"])
        recall = counts[f"{level}_full"] / counts[f"gold_{level}"]
        columns[f"{level}_precision"] = precision
        columns[f"{level}_recall"] = recall
        columns[f"{level}_f1"] = 2 * precision * recall / (precision + recall)
    return pd.DataFrame(columns)


def check_control(frame: pd.DataFrame, guided_tags: Sequence[str]) -> None:
    """Stop unless every guided tag reproduces the main masking table, so both prompts are scored as the paper's are."""
    counts = list(POOLED_COUNTS)
    main = pd.read_csv(MAIN_METRICS_CSV)
    for tag in guided_tags:
        expected = main[main.scrubber == tag].set_index("benchmark")[counts].sort_index()
        observed = frame[frame.scrubber == tag].set_index("benchmark")[counts].sort_index()
        if expected.empty or not observed.equals(expected.loc[observed.index]):
            raise RuntimeError(f"{tag}: control mismatch against {MAIN_METRICS_CSV}")


def answer_counts(path: Path) -> tuple[Counter[str], Counter[str]]:
    """Answer statuses and entity types (upper-cased as the masker reads them) over one output file."""
    statuses: Counter[str] = Counter()
    types: Counter[str] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            statuses[str(record.get(STATUS_COLUMN))] += 1
            for entity in json.loads(record.get(ENTITIES_COLUMN) or "[]"):
                types[str(entity.get("type", "")).strip().upper()] += 1
    return statuses, types


def answer_frames(jobs: Sequence[tuple[str, str, Path]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-benchmark answer statuses of every tag, and each generic tag's entity types pooled over benchmarks."""
    status_rows: list[dict[str, object]] = []
    types_by_tag: dict[str, Counter[str]] = {}
    for tag, benchmark, path in jobs:
        statuses, types = answer_counts(path)
        status_rows.extend(
            {"scrubber": tag, "benchmark": benchmark, "status": status, "documents": count}
            for status, count in statuses.items()
        )
        if tag in GENERIC_TAG_BY_MODEL.values():
            types_by_tag.setdefault(tag, Counter()).update(types)
    type_rows = [
        {"scrubber": tag, "type": kind, "entities": count, "share": count / sum(types.values())}
        for tag, types in types_by_tag.items()
        for kind, count in types.most_common()
    ]
    return pd.DataFrame(status_rows), pd.DataFrame(type_rows)


@app.command()
def main(
    model: list[str] | None = typer.Option(
        None, "--model", help="Guided tags whose generic twin to compare; default gemma4_e4b."
    ),
    workers: int = typer.Option(14, help="Files scored in parallel."),
) -> None:
    """Score both prompts of every model on every benchmark, check the controls and write the comparison tables."""
    models = model or [DEFAULT_MODEL]
    unknown = sorted(set(models) - set(GENERIC_TAG_BY_MODEL))
    if unknown:
        raise typer.BadParameter(f"no generic twin for {unknown}; known: {sorted(GENERIC_TAG_BY_MODEL)}")
    tags = [tag for guided in models for tag in (guided, GENERIC_TAG_BY_MODEL[guided])]
    jobs = [(tag, benchmark, output_path(tag, benchmark)) for tag in tags for benchmark in EVAL_BENCHMARK_NAMES]
    missing = [str(path) for _, _, path in jobs if not path.exists()]
    if missing:
        raise typer.BadParameter(f"missing outputs: {missing}")
    score = partial(evaluate_file, cache_dir=CACHE_DIR, scoring_policy="mask_coverage", kinds=frozenset(PII_KINDS))
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        results = list(pool.map(score, [path for _, _, path in jobs]))
    frame = summary_frame(results)
    check_control(frame, models)
    typer.echo(f"control ok: {', '.join(models)} reproduce {MAIN_METRICS_CSV}")

    counts = list(POOLED_COUNTS)
    per_benchmark = pd.concat(
        [frame[["scrubber", "benchmark"]], micro_rates(frame[counts])], axis=1
    ).assign(unavailable_share=frame["unavailable_documents"] / frame["documents"])
    pooled = micro_rates(
        frame[frame.benchmark.isin(COMPLETE_GOLD_BENCHMARKS)].groupby("scrubber")[counts].sum()
    ).reset_index()
    statuses, types = answer_frames(jobs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_DIR / "metrics.csv", index=False)
    per_benchmark.to_csv(OUT_DIR / "per_benchmark.csv", index=False)
    pooled.to_csv(OUT_DIR / "pooled_complete_gold.csv", index=False)
    statuses.to_csv(OUT_DIR / "statuses.csv", index=False)
    types.to_csv(OUT_DIR / "generic_types.csv", index=False)

    typer.echo(f"\npooled micro over {', '.join(COMPLETE_GOLD_BENCHMARKS)}:")
    typer.echo(pooled.round(3).to_string(index=False))
    typer.echo("\nper benchmark:")
    typer.echo(per_benchmark.round(3).to_string(index=False))
    for tag, rows in types.groupby("scrubber", sort=False):
        typer.echo(f"\n{tag} answer types, top {TOP_TYPES}:")
        typer.echo(rows.head(TOP_TYPES).drop(columns="scrubber").round(4).to_string(index=False))
    typer.echo(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    app()
