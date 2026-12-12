"""Per-field fill of a profile root: the share of rows that state each field and how many distinct values it holds.

    python -m src.edit_regen.datagen.commands.report_profile_fill --root /storage4/scronion/dataset_training/profiles --out fill.md
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.training_export import fill_report, format_fill_report

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Option(..., help="A profile root holding parquet/."),
    out: Path | None = typer.Option(None, help="Write the Markdown table here (and a .json twin)."),
) -> None:
    """Print the table; canonical and provenance columns are skipped, only rendered values count."""
    rows = fill_report(root)
    table = format_fill_report(rows)
    typer.echo(f"{rows[0]['n_rows']:,} rows under {root}")
    typer.echo(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# Field fill of {root}\n\n{table}\n", encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    app()
