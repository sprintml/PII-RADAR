"""Check that a newer template build differs from an older one only in the ways its version allows; the v1 -> v2
and v2 -> v3 rules are in `datagen/templates/compare.py`.

    python -m src.edit_regen.datagen.commands.compare_template_versions --source privasis
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_V2_ROOT, TEMPLATES_V3_ROOT
from src.edit_regen.datagen.templates.compare import compare_builds
from src.edit_regen.datagen.templates.dataset import UNVERSIONED_MANIFEST_VERSION, built_version, shard_paths, source_dir
from src.edit_regen.datagen.templates.types import TEMPLATE_VERSION_V3

app = typer.Typer(add_completion=False)


@app.command()
def main(
    source: str = typer.Option(..., "--source", help="openpii or privasis."),
    old_root: Path = typer.Option(TEMPLATES_V2_ROOT, "--old-root"),
    new_root: Path = typer.Option(TEMPLATES_V3_ROOT, "--new-root"),
) -> None:
    """Walk both builds in lockstep and report every row whose difference the newer version does not allow."""
    old_paths = shard_paths(source_dir(old_root, source))
    new_paths = shard_paths(source_dir(new_root, source))
    if [p.name for p in old_paths] != [p.name for p in new_paths] or not old_paths:
        raise typer.BadParameter("the two builds do not have the same shards")
    new_version = built_version(source_dir(new_root, source)) or UNVERSIONED_MANIFEST_VERSION
    typer.echo(f"{source}: comparing {old_root} -> {new_root} (v{new_version} rules)")
    result = compare_builds(source, old_paths, new_paths, v3=new_version >= TEMPLATE_VERSION_V3)
    typer.echo(f"{source}: {result.n_rows:,} row pairs, allowed differences: {dict(sorted(result.counts.items()))}")
    for problem in result.problems:
        typer.echo(f"  {problem}")
    typer.echo(f"{source}: {result.n_problems:,} problems")
    if result.n_problems:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
