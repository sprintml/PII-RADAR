"""Build, finalize and check the training variants of the templates: `benchmaxing` and `multiperson`, each in the
`old_pii` and `new_pii` PII sets.

- `old_pii`: the 19 v1 types, read from the v1 templates (TEMPLATES_ROOT) by default.
- `new_pii`: those plus USERNAME, URL, OCCUPATION, EMPLOYER, GENERIC_ID, ACCOUNT_NUMBER and IBAN, read from the v3
  templates (TEMPLATES_V3_ROOT) by default.

Each variant has a root of its own (TEMPLATES_BENCHMAXING_ROOT, TEMPLATES_MULTIPERSON_ROOT) with one directory per PII
set and, inside it, one per source (`<root>/<pii set>/<source>`); see `src/edit_regen/datagen/templates/variants.py`.

    python -m src.edit_regen.datagen.commands.build_template_variants build \
        --variant multiperson --pii old_pii --source openpii
    python -m src.edit_regen.datagen.commands.build_template_variants finalize \
        --variant multiperson --pii old_pii --source openpii
    python -m src.edit_regen.datagen.commands.build_template_variants check \
        --variant multiperson --pii old_pii --source openpii
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import typer

from src.edit_regen.datagen.common.paths import (
    TEMPLATES_BENCHMAXING_ROOT,
    TEMPLATES_MULTIPERSON_ROOT,
    TEMPLATES_ROOT,
    TEMPLATES_V3_ROOT,
)
from src.edit_regen.datagen.templates.export import SOURCES
from src.edit_regen.datagen.templates.variants import (
    BENCHMAXING,
    MULTIPERSON,
    NEW_PII,
    OLD_PII,
    PII_SETS,
    VARIANTS,
    build,
    check,
    finalize,
    pii_set_root,
)

app = typer.Typer(add_completion=False)
OUT_ROOT_BY_VARIANT = MappingProxyType({BENCHMAXING: TEMPLATES_BENCHMAXING_ROOT, MULTIPERSON: TEMPLATES_MULTIPERSON_ROOT})
# The first templates for the old PII set, v3 for the new one.
IN_ROOT_BY_PII_SET = MappingProxyType({OLD_PII: TEMPLATES_ROOT, NEW_PII: TEMPLATES_V3_ROOT})
MAX_PROBLEMS = 20
PII_HELP = "old_pii (the 19 v1 types, from v1) or new_pii (plus the seven benchmaxx types, from v3)."
IN_ROOT_HELP = "Defaults to v1 for old_pii and v3 for new_pii."


def _roots(variant: str, pii_set: str, source: str, in_root: Path | None,
           out_root: Path | None) -> tuple[Path, Path]:
    """The input and output template roots."""
    if variant not in VARIANTS:
        raise typer.BadParameter(f"--variant must be one of {VARIANTS}")
    if pii_set not in PII_SETS:
        raise typer.BadParameter(f"--pii must be one of {PII_SETS}")
    if source not in SOURCES:
        raise typer.BadParameter(f"--source must be one of {SOURCES}")
    return in_root or IN_ROOT_BY_PII_SET[pii_set], out_root or OUT_ROOT_BY_VARIANT[variant]


@app.command("build")
def build_command(
    variant: str = typer.Option(..., "--variant", help="benchmaxing or multiperson."),
    pii_set: str = typer.Option(..., "--pii", help=PII_HELP),
    source: str = typer.Option(..., "--source", help="openpii or privasis."),
    in_root: Path | None = typer.Option(None, "--in-root", help=IN_ROOT_HELP),
    out_root: Path | None = typer.Option(None, "--out-root", help="Defaults to the variant's root."),
    workers: int = typer.Option(32, "--workers"),
    limit_per_shard: int | None = typer.Option(None, "--limit-per-shard", help="Rows per shard, for smoke runs."),
    shards: str = typer.Option("", "--shards", help="Comma-separated shard file names, for smoke runs."),
) -> None:
    """Write every shard of one variant, PII set and source."""
    in_root, root = _roots(variant, pii_set, source, in_root, out_root)
    names = [name.strip() for name in shards.split(",") if name.strip()]
    results = build(variant, pii_set, source, in_root, root, workers=workers, limit_per_shard=limit_per_shard,
                    shards=names)
    typer.echo(f"{variant}/{pii_set}/{source}: {sum(r.n_rows for r in results):,} of "
               f"{sum(r.n_rows_in for r in results):,} rows in {len(results)} shards under "
               f"{pii_set_root(root, pii_set) / source}")


@app.command("finalize")
def finalize_command(
    variant: str = typer.Option(..., "--variant"),
    pii_set: str = typer.Option(..., "--pii", help=PII_HELP),
    source: str = typer.Option(..., "--source"),
    in_root: Path | None = typer.Option(None, "--in-root", help=IN_ROOT_HELP),
    out_root: Path | None = typer.Option(None, "--out-root"),
) -> None:
    """Merge the shard stats into manifest.json and print the K distribution."""
    manifest = finalize(variant, pii_set, source, *_roots(variant, pii_set, source, in_root, out_root))
    typer.echo(f"{variant}/{pii_set}/{source}: {manifest['n_rows']:,} of {manifest['n_rows_in']:,} rows")
    for name in ("rows_by_persons", "rows_by_persons_written", "k_reached_by_group", "rows_with_two_values_by_group"):
        typer.echo(f"{name}: {manifest[name]}")
    typer.echo(f"ambiguous name parts: {manifest['ambiguous_name_parts']:,}")


@app.command("check")
def check_command(
    variant: str = typer.Option(..., "--variant"),
    pii_set: str = typer.Option(..., "--pii", help=PII_HELP),
    source: str = typer.Option(..., "--source"),
    in_root: Path | None = typer.Option(None, "--in-root", help=IN_ROOT_HELP),
    out_root: Path | None = typer.Option(None, "--out-root"),
    workers: int = typer.Option(32, "--workers"),
) -> None:
    """Check every row against its input row: offsets, text, value ids, order personas, K and the type set."""
    checked, bad, problems = check(variant, pii_set, source, *_roots(variant, pii_set, source, in_root, out_root),
                                   workers=workers)
    for problem in problems[:MAX_PROBLEMS]:
        typer.echo(problem)
    typer.echo(f"{variant}/{pii_set}/{source}: {checked:,} rows checked, {bad:,} with problems")
    if bad or problems:
        raise typer.Exit(code=1)
    typer.echo("all invariants hold")


if __name__ == "__main__":
    app()
