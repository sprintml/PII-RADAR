"""Export `(user_id, original_story, output_story)` training metadata for the rewriting scrubbers.

    uv run python -m src.edit_regen.datagen.commands.build_rewriter_metadata
    uv run python -m src.edit_regen.datagen.commands.build_rewriter_metadata --scrubber openpipe_regen --scrubber regen
    uv run python -m src.edit_regen.datagen.commands.build_rewriter_metadata --dataset-dir external --split privasis_english
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import SCRUBBED_DIR
from src.edit_regen.datagen.openpii_corpus.rewriter_metadata import (
    DEFAULT_DATASET_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_SCRUBBERS,
    convert_all,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    scrubbed_dir: Path = typer.Option(SCRUBBED_DIR, help="Root of the scrubbed outputs."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Where the JSON arrays are written."),
    dataset_dir: str = typer.Option(DEFAULT_DATASET_DIR, help="Scrubbed subdirectory (story corpus) to export."),
    scrubbers: list[str] = typer.Option(list(DEFAULT_SCRUBBERS), "--scrubber", help="Rewriting scrubbers to export."),
    splits: list[str] = typer.Option([], "--split", help="Only these splits of the dataset dir (default: every split)."),
    dedup_templates: bool = typer.Option(
        False, "--dedup-templates/--no-dedup-templates", help="Keep only the first record per template."
    ),
) -> None:
    """Write one `<split>.<scrubber>.json` per scrubbed file of the chosen rewriters."""
    summaries = convert_all(
        scrubbed_dir,
        out_dir,
        dataset_dir=dataset_dir,
        scrubbers=scrubbers,
        splits=splits or None,
        dedup_templates=dedup_templates,
    )
    for summary in summaries:
        typer.echo(
            f"{summary.out_path}: {summary.records} records ({summary.unchanged_records} unchanged, "
            f"{summary.dup_templates_skipped} duplicate templates skipped)"
        )
    typer.echo(f"Wrote {len(summaries)} files into {out_dir}/")


if __name__ == "__main__":
    app()
