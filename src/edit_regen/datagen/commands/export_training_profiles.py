"""Write the training view of a profile root: the same rows reduced to the unified schema (the fields both
the synthetic set and the Mockaroo export state, under the synthetic set's names, plus `source`), shard
for shard, parquet and jsonl. Canonical twins, provenance and the audit lists never make it across.

    python -m src.edit_regen.datagen.commands.export_training_profiles \\
        --full-root /storage4/scronion/dataset_full/profiles \\
        --out /storage4/scronion/dataset_training/profiles
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.training_export import export_training_root

app = typer.Typer(add_completion=False)


@app.command()
def main(
    full_root: Path = typer.Option(..., help="A profile root holding parquet/, jsonl/ and manifest.json."),
    out: Path = typer.Option(..., help="Where the training view is written."),
    workers: int = typer.Option(16, help="Shards rewritten in parallel."),
) -> None:
    """Rewrite every shard without the audit columns and record what was dropped in the manifest."""
    manifest = export_training_root(full_root, out, workers=workers)
    typer.echo(f"wrote {manifest['n_rows']:,} rows in {manifest['num_shards']} shards to {out}")
    typer.echo(f"  source: {manifest['source']}; renamed: {manifest['renamed_columns']}")
    typer.echo(f"  dropped columns: {' '.join(manifest['dropped_columns'])}")


if __name__ == "__main__":
    app()
