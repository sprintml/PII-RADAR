"""Validate a dataset's PII annotations (`validate`, sharded with --num-shards/--shard-index), merge the shard reports
into a scorecard (`report`), or write filtered copies (`filter`)."""

import json
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.datagen.common.env import load_project_env

load_project_env()

import typer  # noqa: E402

from src.datagen.commands._cli import check_choice  # noqa: E402
from src.datagen.common.paths import CORPORA_DIR, QUALITY_ROOT  # noqa: E402
from src.datagen.pii_quality import gazetteers  # noqa: E402
from src.datagen.pii_quality.adapters.base import get_adapter  # noqa: E402
from src.datagen.pii_quality.datasets import (  # noqa: E402
    FILTERED_SUBDIR, MOVE_TO_IGNORE, QUALITY_SUBDIR, get_spec, list_datasets, quality_dir, shard_paths,
)
from src.datagen.pii_quality.filter import (  # noqa: E402
    FilterPolicy, filter_corpus_documents, filter_personas, load_retired_spans, write_dropped_manifest,
)
from src.datagen.pii_quality.pipeline import iter_validated  # noqa: E402
from src.datagen.pii_quality.report import DatasetReport, merge_reports, write_scorecard  # noqa: E402
from src.datagen.pii_quality.verdict import Status  # noqa: E402

app = typer.Typer(add_completion=False)
PROGRESS_EVERY = 20_000
DEFAULT_REFERENCE_DATE = "2026-01-01"


def _tool_versions() -> dict[str, str]:
    """The validator library versions: a verdict is only reproducible alongside them."""
    versions = {}
    for package in ("python-stdnum", "phonenumbers", "tldextract", "dateparser"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    return versions


@app.command()
def validate(
    dataset: str = typer.Option(..., help=f"One of: {', '.join(list_datasets())}."),
    out_dir: Path = typer.Option(QUALITY_ROOT, "--out-dir", help="Root for the quality outputs."),
    num_shards: int = typer.Option(1, help="Split the dataset across processes."),
    shard_index: int = typer.Option(0, help="This process's shard in [0, num_shards)."),
    limit: int | None = typer.Option(None, help="Stop after this many documents in this shard."),
    reference_date: str = typer.Option(
        DEFAULT_REFERENCE_DATE, help="Date that age and plausibility checks are relative to."
    ),
    no_sweep: bool = typer.Option(False, "--no-sweep", help="Skip the unannotated-PII sweep."),
) -> None:
    """Write per-span verdicts, document findings and a shard report for ``dataset``."""
    check_choice(dataset, list_datasets(), "--dataset")
    if num_shards < 1:
        raise typer.BadParameter("num_shards must be >= 1")
    if not 0 <= shard_index < num_shards:
        raise typer.BadParameter(f"shard_index must be in [0, {num_shards})")
    try:
        reference = date.fromisoformat(reference_date)
    except ValueError as error:
        raise typer.BadParameter(f"--reference-date must be ISO format: {error}") from error
    spec = get_spec(dataset)
    adapter = get_adapter(spec.adapter, **dict(spec.adapter_kwargs))
    dataset_dir = quality_dir(out_dir, dataset)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"shard-{shard_index}-of-{num_shards}"
    run_sweep = not no_sweep and spec.run_sweep
    report = DatasetReport(
        dataset=dataset,
        config={
            "reference_date": reference.isoformat(),
            "num_shards": num_shards,
            "shard_index": shard_index,
            "taxonomy_key": spec.taxonomy_key,
            "sweep": run_sweep,
            # A city-realism rate is only comparable across datasets scored against the same reference sets.
            "reference_sets": gazetteers.available(),
            "tool_versions": _tool_versions(),
        },
    )
    warned_labels: set[str] = set()
    documents = adapter.iter_documents(limit=limit, num_shards=num_shards, shard_index=shard_index)
    with (
        (dataset_dir / f"verdicts.{suffix}.jsonl").open("w", encoding="utf-8") as verdict_file,
        (dataset_dir / f"findings.{suffix}.jsonl").open("w", encoding="utf-8") as finding_file,
    ):
        for _, span_verdicts, findings in iter_validated(documents, taxonomy_key=spec.taxonomy_key,
                                                         reference_date=reference, warned_labels=warned_labels,
                                                         run_sweep=run_sweep):
            for span_verdict in span_verdicts:
                verdict_file.write(json.dumps(span_verdict.as_dict(), ensure_ascii=False) + "\n")
            for finding in findings:
                finding_file.write(json.dumps(finding.as_dict(), ensure_ascii=False) + "\n")
            report.update(span_verdicts, findings)
            if report.n_documents % PROGRESS_EVERY == 0:
                typer.echo(f"  {report.n_documents:,} documents, {report.n_spans:,} spans")
    report.unmapped_labels = warned_labels
    report.write(dataset_dir / f"report.{suffix}.json")
    typer.echo(f"{dataset}: {report.n_documents:,} documents, {report.n_spans:,} spans, invalid rate "
               f"{report.invalid_rate:.1%} of verified, checkable coverage {report.checkable_coverage:.1%}")
    if warned_labels:
        typer.echo(f"  {len(warned_labels):,} unmapped labels, e.g. {sorted(warned_labels)[:20]}")


@app.command()
def report(
    out_dir: Path = typer.Option(QUALITY_ROOT, "--out-dir", help="Root the validation runs wrote to."),
    dataset: list[str] = typer.Option([], "--dataset", help="Limit to these datasets (repeatable)."),
) -> None:
    """Merge shard reports per dataset into its `report.json`, then write `scorecard.json` and `scorecard.csv`."""
    root = out_dir / QUALITY_SUBDIR
    if not root.exists():
        raise typer.BadParameter(f"no quality outputs under {root}")
    reports = []
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if dataset and dataset_dir.name not in dataset:
            continue
        paths = shard_paths(dataset_dir, "report")
        if not paths:
            typer.echo(f"{dataset_dir.name}: no shard reports, skipped")
            continue
        merged = merge_reports(DatasetReport.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in paths)
        merged.write(dataset_dir / "report.json")
        reports.append(merged)
        typer.echo(f"{merged.dataset:32} {merged.n_documents:>9,} docs  {merged.n_spans:>10,} spans  "
                   f"invalid {merged.invalid_rate:6.1%}  suspect {merged.suspect_rate:6.1%}  "
                   f"density {merged.defect_density:6.1%}  coverage {merged.checkable_coverage:6.1%}")
    if not reports:
        raise typer.BadParameter("nothing to merge")
    write_scorecard(reports, out_dir)
    typer.echo(f"\nwrote {out_dir / 'scorecard.csv'}")


def _filter_corpus(dataset: str, source_dir: Path, destination: Path, retired: dict[str, dict[int, list[str]]]) -> None:
    """Rewrite a built corpus with its retired spans moved into `ignore_spans`, and reconcile its personas."""
    documents = destination / "documents.jsonl"
    filter_report = filter_corpus_documents(source_dir / "documents.jsonl", documents, retired, dataset=dataset,
                                            move_to_ignore=True)
    n_personas, dropped_labels = filter_personas(source_dir / "personas.json", documents, destination / "personas.json")
    metadata_path = source_dir / "metadata.json"
    if metadata_path.exists():
        (destination / "metadata.json").write_text(metadata_path.read_text(encoding="utf-8"), encoding="utf-8")
    (destination / "filter_report.json").write_text(json.dumps(filter_report.as_dict(), ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    typer.echo(f"{dataset}: retired {filter_report.n_spans_retired:,} of {filter_report.n_spans_in:,} spans "
               f"({filter_report.n_spans_retired / filter_report.n_spans_in:.1%}) into ignore_spans")
    typer.echo(f"  {n_personas:,} personas reconciled; labels no longer covered: {dict(dropped_labels.most_common(5))}")
    typer.echo(f"  wrote {documents}")


@app.command("filter")
def filter_dataset(
    dataset: str = typer.Option(..., help=f"One of: {', '.join(list_datasets())}."),
    out_dir: Path = typer.Option(QUALITY_ROOT, "--out-dir", help="Root the validation runs wrote to."),
    corpora_dir: Path = typer.Option(CORPORA_DIR, "--corpora-dir", help="Source corpora directory."),
    drop_suspect: bool = typer.Option(
        False, "--drop-suspect", help="Also retire SUSPECT spans. Off by default: those are judgment calls."
    ),
) -> None:
    """Write a filtered copy with invalid spans retired; text is never modified."""
    spec = get_spec(dataset)
    verdict_paths = shard_paths(quality_dir(out_dir, dataset), "verdicts")
    if not verdict_paths:
        raise typer.BadParameter(f"no verdicts under {quality_dir(out_dir, dataset)}; run `pii_quality validate` first")
    statuses = {Status.INVALID, Status.SUSPECT} if drop_suspect else {Status.INVALID}
    retired = load_retired_spans(verdict_paths, FilterPolicy(drop_statuses=frozenset(statuses)))
    destination = out_dir / FILTERED_SUBDIR / dataset
    destination.mkdir(parents=True, exist_ok=True)
    if spec.filter_policy == MOVE_TO_IGNORE:
        _filter_corpus(dataset, corpora_dir / dataset, destination, retired)
        return
    n_retired = sum(len(spans) for spans in retired.values())
    write_dropped_manifest(retired, destination / "dropped_spans.jsonl")
    typer.echo(f"{dataset}: {n_retired:,} spans marked for removal in {destination / 'dropped_spans.jsonl'}")


if __name__ == "__main__":
    app()
