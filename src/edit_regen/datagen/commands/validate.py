"""Re-assert the on-disk invariants of a built corpus or a contact-profiles file.

    uv run python -m src.edit_regen.datagen.commands.validate corpus $DATA/corpora/openpii_english
    uv run python -m src.edit_regen.datagen.commands.validate contact-profiles $DATA/profiles/openpii_english.jsonl
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import typer

from src.edit_regen.datagen.openpii_corpus.contact_profiles import validate_profiles
from src.edit_regen.datagen.openpii_corpus.validate import validate_corpus

app = typer.Typer(add_completion=False)


def _emit(report: Mapping[str, object], label: str) -> None:
    """Print the failures and exit non-zero on any, so the command can gate a batch loop."""
    typer.echo(f"{label}: {report['n_failures']} failures")
    for failure in report["failures"]:  # type: ignore[union-attr]
        typer.echo(f"  FAIL: {failure}")
    if not report["passed"]:
        raise typer.Exit(code=1)
    typer.echo("validation passed")


@app.command()
def corpus(corpus_dir: Path = typer.Argument(..., help="Directory holding personas.json + documents.jsonl.")) -> None:
    """Validate a corpus directory; writes `<dir>/validation_report.json`."""
    report = validate_corpus(corpus_dir)
    _emit(report, f"{corpus_dir}: {report['n_personas']:,} personas, {report['n_documents']:,} documents")


@app.command("contact-profiles")
def contact_profiles(profiles_path: Path = typer.Argument(..., help="A `<source>_<group>.jsonl` profiles file.")) -> None:
    """Validate a contact-profiles JSONL; writes `<path>.validation_report.json`."""
    report = validate_profiles(profiles_path)
    _emit(report, f"{profiles_path}: {report['n_profiles']:,} profiles")


if __name__ == "__main__":
    app()
