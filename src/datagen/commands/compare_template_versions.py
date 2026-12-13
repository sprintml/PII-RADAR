"""Check that a newer template build differs from an older one only in the ways its version allows."""

from pathlib import Path

import typer

from src.datagen.commands._cli import echo_lines, exit_if
from src.datagen.common.paths import TEMPLATES_V2_ROOT, TEMPLATES_V3_ROOT
from src.datagen.templates.compare import compare_builds
from src.datagen.templates.dataset import UNVERSIONED_MANIFEST_VERSION, built_version, shard_paths, source_dir
from src.datagen.templates.types import TEMPLATE_VERSION_V3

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
    echo_lines(f"  {problem}" for problem in result.problems)
    typer.echo(f"{source}: {result.n_problems:,} problems")
    exit_if(result.n_problems)


if __name__ == "__main__":
    app()
