"""Convert scrubbed story files into training metadata with verified redaction tags.

    uv run python -m src.edit_regen.datagen.commands.build_training_metadata
    uv run python -m src.edit_regen.datagen.commands.build_training_metadata --focus-dir external --rebuild-all
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import SCRUBBED_DIR, TRAINING_METADATA_DIR
from src.edit_regen.datagen.openpii_corpus.training_metadata import DEFAULT_FOCUS_DIRS, DEFAULT_WORKERS, convert_all

app = typer.Typer(add_completion=False)


@app.command()
def main(
    scrubbed_dir: Path = typer.Option(SCRUBBED_DIR, help="Root of the scrubbed outputs."),
    out_dir: Path = typer.Option(TRAINING_METADATA_DIR, help="Where the metadata JSON arrays are written."),
    focus_dirs: list[str] = typer.Option(list(DEFAULT_FOCUS_DIRS), "--focus-dir", help="Scrubbed subdirectories to convert."),
    workers: int = typer.Option(DEFAULT_WORKERS, help="Files converted in parallel."),
    dedup_templates: bool = typer.Option(True, "--dedup-templates/--no-dedup-templates", help="Keep one record per template."),
    rebuild_all: bool = typer.Option(False, "--rebuild-all", help="Convert every file, not only stale or missing ones."),
) -> None:
    """Rebuild the metadata files whose scrubbed input or ground truth changed."""
    results = convert_all(
        scrubbed_dir, out_dir, focus_dirs, workers=workers, dedup_templates=dedup_templates, skip_fresh=not rebuild_all
    )
    total_leaky = sum(res["records_with_unredacted"] for res in results)
    total_fp_masks = sum(res["fp_masks"] for res in results)
    total_fp_records = sum(res["records_with_fp"] for res in results)
    total_unverifiable = sum(res["unverifiable_mask_records"] for res in results)
    total_missing = sum(res["missing_profiles"] for res in results)
    typer.echo(
        f"Converted {len(results)} files into {out_dir}/: {total_leaky} records still carried PII "
        f"(tagged UNREDACTED), {total_fp_masks} false-positive masks (tagged FP, in {total_fp_records} "
        f"records), {total_unverifiable} records with unverifiable mask types, {total_missing} missing profiles"
    )


if __name__ == "__main__":
    app()
