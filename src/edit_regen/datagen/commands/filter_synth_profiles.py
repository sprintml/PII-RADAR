"""Write the subset of a synth-profile build passing every rule in
`src/edit_regen/datagen/synth_profiles/quality_filter.py`, through the build's own `ShardWriter` (schema-identical
output); `--verdicts` must come from `python -m src.edit_regen.datagen.commands.pii_quality validate`.

    python -m src.edit_regen.datagen.commands.filter_synth_profiles \\
        --root /data2/bartekmarek/PII_screp/synth_profiles_regen \\
        --verdicts /data2/bartekmarek/PII_screp/quality/synth_profiles_regen \\
        --out /storage4/multimodal_memorization/ReGen/profiles
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.quality_filter import NoShardsError, filter_build

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Option(
        ..., help="Build root holding parquet/, jsonl/ and manifest.json."
    ),
    verdicts: Path = typer.Option(
        ..., help="Quality directory with verdicts.shard-*.jsonl for this build."
    ),
    out: Path = typer.Option(
        ..., help="Where the filtered set is written (parquet/, jsonl/, manifest)."
    ),
    dataset: str = typer.Option(
        "synth_profiles_regen", help="Dataset id the verdicts were graded under."
    ),
    num_shards: int = typer.Option(16, help="Output shards."),
    workers: int = typer.Option(
        32, help="Processes for reading and filtering input shards."
    ),
    write_workers: int = typer.Option(
        4, help="Forked processes writing output shards; each grows by ~11 GB of private memory on a 7M-row set."
    ),
) -> None:
    """Keep only records every checkable field of which is verified and authority-backed."""
    try:
        manifest = filter_build(
            root,
            verdicts,
            out,
            dataset=dataset,
            num_shards=num_shards,
            workers=workers,
            write_workers=write_workers,
            echo=typer.echo,
        )
    except NoShardsError as error:
        raise typer.BadParameter(str(error)) from None
    typer.echo(f"wrote {num_shards} shards to {out}")
    typer.echo(f"  by region: {manifest['count_by_region']}")
    typer.echo(f"  dropped: {manifest['dropped_by_reason']}")


if __name__ == "__main__":
    app()
