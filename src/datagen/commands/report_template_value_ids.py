"""Report on the `value_id`s of a v3 template build: how many documents hold two or more values of a type (the pool
that teaches "a -> a', b -> b'"), the name mentions left ambiguous, and for OpenPII the agreement with the upstream
`label_index`."""

from pathlib import Path

import typer

from src.datagen.common.paths import TEMPLATES_V3_ROOT
from src.datagen.templates.dataset import shard_paths, source_dir
from src.datagen.templates.openpii import SOURCE_OPENPII
from src.datagen.templates.value_id_report import value_id_report

app = typer.Typer(add_completion=False)


@app.command()
def main(
    source: str = typer.Option(..., "--source", help="openpii or privasis."),
    out_root: Path = typer.Option(TEMPLATES_V3_ROOT, "--out-root"),
) -> None:
    """Stream every shard of one source and print the per-type value counts."""
    paths = shard_paths(source_dir(out_root, source))
    if not paths:
        raise typer.BadParameter(f"no parquet shards under {source_dir(out_root, source)}")
    report = value_id_report(source, paths)
    n_rows, several = report.n_rows, report.rows_with_any_several
    typer.echo(f"{source}: {n_rows:,} rows; rows with 2+ values of some family: {several:,} ({several / n_rows:.1%})")
    typer.echo(f"  {'family':<16} {'rows':>10} {'rows 2+ values':>15} {'share':>7} {'max':>5}")
    for family, count in report.rows_with.most_common():
        typer.echo(f"  {family:<16} {count:>10,} {report.rows_with_several[family]:>15,} "
                   f"{report.rows_with_several[family] / count:>7.1%} {report.max_values[family]:>5}")
    typer.echo(f"ambiguous name mentions: {report.ambiguous_mentions:,} in {report.rows_with_ambiguity:,} rows")
    if source == SOURCE_OPENPII and report.index_groups:
        one_id = report.index_groups_one_id / report.index_groups
        one_index = report.id_groups_one_index / report.id_groups
        typer.echo(f"label_index agreement (non-name spans): {one_id:.2%} of (type, label_index) groups hold one "
                   f"value_id; {one_index:.2%} of value_ids sit under one (type, label_index)")


if __name__ == "__main__":
    app()
