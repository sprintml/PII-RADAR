"""Build the `<TYPE>`-placeholder template dataset from one source, one parquet shard per worker.

Sources: OpenPII, Privasis-Zero, and (2026-10-10) Gretel's synthetic financial documents (`gretel_finance`) and Privy
protocol traces (`privy`), the last two written to TEMPLATES_V3_EXTRA_ROOT so that nothing reading the v3 root changes.
Writes the v3 dataset (27 placeholder types, every spelling of a number masked, `value_id` on every span) under
TEMPLATES_V3_ROOT by default; `--template-version 2` reproduces v2 and `--template-version 1` the v1 build that
`regen_new_better` trains on (19 types, OpenPII and Privasis only). The v1 and v2 roots are never a default, and a
directory built as another version is refused.

    python -m src.edit_regen.datagen.commands.build_templates build --source openpii --num-shards 32 --workers 32
    python -m src.edit_regen.datagen.commands.build_templates finalize --source openpii
    python -m src.edit_regen.datagen.commands.build_templates prepare-privy
    python -m src.edit_regen.datagen.commands.build_templates build --source privy \
        --out-root /storage4/scronion/dataset_templates_v3_extra
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.hf_data import PRIVY_TRAIN_MEMBER, privy_train_jsonl_path, privy_zip_path
from src.edit_regen.datagen.common.paths import TEMPLATES_V3_ROOT
from src.edit_regen.datagen.synth_profiles.writer import write_manifest
from src.edit_regen.datagen.templates.export import SOURCES, ShardStats, build, finalize
from src.edit_regen.datagen.templates.privy_prepare import prepare_jsonl
from src.edit_regen.datagen.templates.types import TEMPLATE_VERSION

app = typer.Typer(add_completion=False)


def _check_source(source: str) -> str:
    if source not in SOURCES:
        raise typer.BadParameter(f"--source must be one of {SOURCES}")
    return source


@app.command("build")
def build_command(
    source: str = typer.Option(..., "--source", help="openpii, privasis, gretel_finance or privy."),
    out_root: Path = typer.Option(TEMPLATES_V3_ROOT, "--out-root", help="Root holding one directory per source."),
    num_shards: int = typer.Option(32, "--num-shards"),
    workers: int = typer.Option(32, "--workers"),
    shard_indices: str = typer.Option("", "--shard-indices", help="Comma-separated subset of shard indices."),
    limit_per_shard: int | None = typer.Option(None, "--limit-per-shard", help="Rows per shard, for smoke runs."),
    jsonl: bool = typer.Option(True, "--jsonl/--no-jsonl", help="Also write the gzipped JSONL mirror."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rebuild shards whose stats file already exists."),
    template_version: int = typer.Option(TEMPLATE_VERSION, "--template-version", help="1 or 2 reproduces that build."),
) -> None:
    """Write the shards of one source; existing shards are skipped so reruns resume."""
    _check_source(source)
    indices = [int(part) for part in shard_indices.split(",") if part.strip()] or None

    def report(stats: ShardStats) -> None:
        typer.echo(f"shard {stats.shard_index:05d}: {stats.n_rows:,} rows, {stats.n_possible_leak:,} flagged")

    results = build(
        source, out_root, num_shards=num_shards, workers=workers, shard_indices=indices,
        limit_per_shard=limit_per_shard, jsonl=jsonl, overwrite=overwrite, on_shard=report,
        version=template_version,
    )
    typer.echo(f"built {len(results)} shard(s) into {out_root / source}")


@app.command("finalize")
def finalize_command(
    source: str = typer.Option(..., "--source", help="openpii, privasis, gretel_finance or privy."),
    out_root: Path = typer.Option(TEMPLATES_V3_ROOT, "--out-root"),
) -> None:
    """Aggregate shard stats into manifest.json (and the Privasis key report)."""
    _check_source(source)
    manifest = finalize(source, out_root)
    typer.echo(f"{source}: {manifest['n_rows']:,} rows in {manifest['n_shards_built']} shards")
    typer.echo(f"count_by_type: {manifest['count_by_type']}")
    typer.echo(f"possible_leak rows: {manifest['n_possible_leak']:,}")


@app.command("prepare-privy")
def prepare_privy_command(
    overwrite: bool = typer.Option(False, "--overwrite", help="Rewrite an existing JSONL."),
) -> None:
    """Write Privy's small train split (one JSON array in the dataset zip) as JSONL, with a provider census beside."""
    target = privy_train_jsonl_path()
    if target.exists() and not overwrite:
        typer.echo(f"skip: {target} exists")
        return
    summary = prepare_jsonl(privy_zip_path(), PRIVY_TRAIN_MEMBER, target)
    write_manifest(target.with_suffix(".census.json"), summary)
    typer.echo(f"{summary['n_records']:,} records -> {target}; bytes repr {summary['n_bytes_repr']:,} "
               f"(escaped {summary['n_bytes_repr_escaped']:,}), provider mismatch {summary['n_provider_mismatch']:,}")


if __name__ == "__main__":
    app()
