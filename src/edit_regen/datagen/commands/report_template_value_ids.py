"""Report on the `value_id`s of a v3 template build: how many documents hold two or more values of a type.

Those documents are the pool that teaches "a -> a', b -> b'". The report also counts name mentions left ambiguous
(a part contained in two people) and, for OpenPII, the agreement with the upstream `label_index` (the span
`persona`), which counts distinct values per label.

    python -m src.edit_regen.datagen.commands.report_template_value_ids --source privasis
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_V3_ROOT
from src.edit_regen.datagen.templates.dataset import shard_paths, source_dir
from src.edit_regen.datagen.templates.openpii import SOURCE_OPENPII
from src.edit_regen.datagen.templates.value_id_report import value_id_report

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
    typer.echo(f"{source}: {n_rows:,} rows; rows with 2+ values of some family: {several:,} "
               f"({several / n_rows:.1%})")
    typer.echo(f"  {'family':<16} {'rows':>10} {'rows 2+ values':>15} {'share':>7} {'max':>5}")
    for family, count in report.rows_with.most_common():
        typer.echo(f"  {family:<16} {count:>10,} {report.rows_with_several[family]:>15,} "
                   f"{report.rows_with_several[family] / count:>7.1%} {report.max_values[family]:>5}")
    typer.echo(f"ambiguous name mentions: {report.ambiguous_mentions:,} in {report.rows_with_ambiguity:,} rows")
    if source == SOURCE_OPENPII and report.index_groups:
        typer.echo(f"label_index agreement (non-name spans): {report.index_groups_one_id / report.index_groups:.2%} of "
                   f"(type, label_index) groups hold one value_id; "
                   f"{report.id_groups_one_index / report.id_groups:.2%} of value_ids sit under one (type, label_index)")


if __name__ == "__main__":
    app()
