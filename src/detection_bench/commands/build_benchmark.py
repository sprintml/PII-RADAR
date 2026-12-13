"""Export one external PII benchmark (or all four) into `data/detection_bench/benchmarks/<name>/documents.jsonl`.

    python -m src.detection_bench.commands.build_benchmark --name all
    python -m src.detection_bench.commands.build_benchmark --name nemotron_test --limit 200 --out-dir /tmp/nemotron_smoke

The records follow the corpus schema (`sample_id`, `text`, `spans`, `ignore_spans`, ...), so
`src.detection_bench.commands.run_scrub --keep-all` and the scrub-eval notebook read them unchanged.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.benchmarks.export import export_benchmark
from src.detection_bench.benchmarks.registry import ALL, BENCHMARK_NAMES, SPEC_BY_NAME
from src.detection_bench.common.paths import BENCHMARKS_DIR

app = typer.Typer(add_completion=False)

TOP_LABELS_TO_ECHO = 25


def git_commit_hash() -> str | None:
    """Current repository commit, for provenance in metadata; None outside a repo."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


@app.command()
def main(
    name: str = typer.Option(..., "--name", help=f"One of {list(BENCHMARK_NAMES)} or '{ALL}'."),
    out_dir: Path | None = typer.Option(None, help="Directory for the files; default data/detection_bench/benchmarks/<name>."),
    limit: int | None = typer.Option(None, help="Optional prefix of documents (smoke builds)."),
) -> None:
    """Read the benchmark through its adapter, normalize labels, write documents and metadata."""
    if name != ALL and name not in SPEC_BY_NAME:
        raise typer.BadParameter(f"--name must be one of {list(BENCHMARK_NAMES)} or '{ALL}'")
    if name == ALL and out_dir is not None:
        raise typer.BadParameter("--out-dir only applies to a single benchmark")
    names = list(BENCHMARK_NAMES) if name == ALL else [name]
    commit = git_commit_hash()
    for benchmark in names:
        spec = SPEC_BY_NAME[benchmark]
        target = out_dir or BENCHMARKS_DIR / benchmark
        documents_path, metadata = export_benchmark(spec, target, limit=limit, git_commit=commit)
        expected = spec.expected_documents
        note = "" if expected is None else f" (expected {expected:,}){' with --limit' if limit else ''}"
        typer.echo(f"[{benchmark}] wrote {metadata['n_documents']:,} documents{note} -> {documents_path}")
        typer.echo(
            f"  chars={metadata['n_chars']:,} spans={metadata['n_spans']:,} dropped_spans={metadata['dropped_spans']:,} "
            f"distinct_source_labels={metadata['n_distinct_source_labels']:,}"
        )
        counts = metadata["span_counts_by_label"]
        top = list(counts.items())[:TOP_LABELS_TO_ECHO]
        typer.echo("  labels: " + ", ".join(f"{label}={count:,}" for label, count in top))
        unmapped = metadata["unmapped_source_labels"]
        if unmapped:
            head = list(unmapped.items())[:TOP_LABELS_TO_ECHO]
            typer.echo(f"  unmapped source labels ({len(unmapped)} shown of top {TOP_LABELS_TO_ECHO}): " + ", ".join(f"{k}={v}" for k, v in head))
        if limit is None and expected is not None and metadata["n_documents"] != expected:
            typer.echo(f"  WARNING: document count differs from the expected {expected:,}", err=True)


if __name__ == "__main__":
    app()
