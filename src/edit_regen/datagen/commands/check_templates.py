"""Verify a built template dataset: placeholder/value invariants at every span, unique ids, manifest counts.

Two leak reports never fail the check:
- a masked value standing verbatim elsewhere as a whole word;
- per number type, masked values whose other spelling still stands unmasked (`respelling_hits`, the v3 search).
  Expect ~0 from v3 on.

    python -m src.edit_regen.datagen.commands.check_templates --source openpii \
        --out-root /storage4/scronion/dataset_templates_v3
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_ROOT
from src.edit_regen.datagen.templates.check import TooManyProblems, check_dataset
from src.edit_regen.datagen.templates.dataset import shard_paths, source_dir

app = typer.Typer(add_completion=False)


@app.command()
def main(
    source: str = typer.Option(..., "--source", help="openpii, privasis or multi_person."),
    out_root: Path = typer.Option(TEMPLATES_ROOT, "--out-root"),
    max_errors: int = typer.Option(20, "--max-errors", help="Stop after this many reported problems."),
) -> None:
    """Stream every shard and report the first invariant violations."""
    out_dir = source_dir(out_root, source)
    paths = shard_paths(out_dir)
    if not paths:
        raise typer.BadParameter(f"no parquet shards under {out_dir}")
    try:
        result = check_dataset(source, out_dir, paths, max_errors=max_errors)
    except TooManyProblems as stop:
        for line in stop.errors:
            typer.echo(line)
        raise typer.Exit(code=1) from None
    for line in result.errors:
        typer.echo(line)
    for line in result.survivors[:max_errors]:
        typer.echo(line)
    typer.echo(f"{source}: {result.n_rows:,} rows in {len(paths)} shards, {result.n_flagged:,} flagged possible_leak, "
               f"{len(result.survivors):,} spans whose value survives elsewhere in the template")
    for type_name, count in sorted(result.count_by_type.items()):
        typer.echo(f"  {type_name:<20} {count:>10,}")
    for line in result.respelled_examples:
        typer.echo(line)
    typer.echo("masked numbers (distinct per row) whose other spelling stands unmasked in the template:")
    for type_name in sorted(result.respelled_checked):
        typer.echo(f"  {type_name:<20} {result.respelled_survivors[type_name]:>8,} of "
                   f"{result.respelled_checked[type_name]:>10,}")
    if result.errors:
        raise typer.Exit(code=1)
    typer.echo("all invariants hold")


if __name__ == "__main__":
    app()
