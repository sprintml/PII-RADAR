"""Write the v2 full profile roots: every v1 set copied with a `generic_id` column, unique across all sets.

The sets are processed in the order given and share one table of issued identifiers, so a value is never repeated
across ours and Mockaroo. v1 is only read; afterwards each v2 set is compared with its v1 source.

    python -m src.edit_regen.datagen.commands.add_generic_ids --full-root /storage4/scronion/dataset_full \\
        --out-root /storage4/scronion/dataset_full_v2 --sets profiles,mockaroo_profiles
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.paths import PROFILES_FULL_ROOT, PROFILES_FULL_V2_ROOT
from src.edit_regen.datagen.synth_profiles.generic_ids import check_set, duplicate_generic_ids, write_set

app = typer.Typer(add_completion=False)
DEFAULT_SETS = "profiles,mockaroo_profiles"


@app.command()
def main(
    full_root: Path = typer.Option(PROFILES_FULL_ROOT, help="The v1 root holding one directory per set."),
    out_root: Path = typer.Option(PROFILES_FULL_V2_ROOT, help="The v2 root; must differ from --full-root."),
    sets: str = typer.Option(DEFAULT_SETS, help="Comma-separated set directories, in the order ids are issued."),
    workers: int = typer.Option(8, help="Shards rewritten in parallel."),
) -> None:
    """Issue the identifiers set by set, write both formats, then check every v2 set against v1."""
    if full_root.resolve() == out_root.resolve():
        raise typer.BadParameter("--out-root must differ from --full-root: v1 is never rewritten")
    names = [name.strip() for name in sets.split(",") if name.strip()]
    taken: set[str] = set()
    for name in names:
        manifest = write_set(full_root / name, out_root / name, taken, workers=workers)
        typer.echo(f"{name}: wrote {manifest['v2']['n_rows']:,} rows to {out_root / name} ({len(taken):,} ids issued)")
    failed = False
    for name in names:
        problems = check_set(full_root / name, out_root / name)
        for problem in problems[:20]:
            typer.echo(f"{name}: {problem}")
        failed = failed or bool(problems)
        typer.echo(f"{name}: {'FAILED' if problems else 'matches v1 apart from generic_id'}")
    duplicates = duplicate_generic_ids([out_root / name for name in names])
    typer.echo(f"duplicate generic_ids across {', '.join(names)}: {duplicates:,}")
    if failed or duplicates:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
