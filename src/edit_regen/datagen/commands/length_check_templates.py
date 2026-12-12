"""Turn our stories and the benchmark documents into fill-in templates for pii_masker's CTC length check (the
conversion is `datagen/templates/length_check.py`).

    python -m src.edit_regen.datagen.commands.length_check_templates --dataset nemotron_test
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from src.edit_regen.datagen.templates.length_check import DATASETS, DEFAULT_MAX_DOCUMENTS, OUT_ROOT, write_templates

app = typer.Typer(add_completion=False)


@app.command()
def main(
    dataset: Annotated[str, typer.Option(help=f"One of {DATASETS}.")],
    out_root: Path = OUT_ROOT,
    max_documents: Annotated[
        int, typer.Option(help="Keep a random sample of this many documents if the dataset has more.")
    ] = DEFAULT_MAX_DOCUMENTS,
) -> None:
    """Write the templates of one dataset where the training code's data builder can read them."""
    if dataset not in DATASETS:
        raise typer.BadParameter(f"unknown dataset {dataset!r}; choose one of {DATASETS}")
    rows, path = write_templates(dataset, out_root, max_documents)
    pieces = sum(len(row["spans"]) + len(row["kept_pii"]) for row in rows)
    typer.echo(f"{dataset}: {len(rows)} templates with {pieces} pieces of personal data -> {path}")


if __name__ == "__main__":
    app()
