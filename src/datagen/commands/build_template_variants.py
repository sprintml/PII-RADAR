"""Build, finalize and check the training variant of the templates, `multiperson`, in two PII sets: `old_pii` (the 19 v1
types, read from the v1 templates) and `new_pii` (those plus USERNAME, URL, OCCUPATION, EMPLOYER, GENERIC_ID,
ACCOUNT_NUMBER and IBAN, read from v3). Written to `<TEMPLATES_MULTIPERSON_ROOT>/<pii set>/<source>`."""

from pathlib import Path
from types import MappingProxyType

import typer

from src.datagen.commands._cli import check_choice, echo_lines, exit_if
from src.datagen.common.paths import TEMPLATES_MULTIPERSON_ROOT, TEMPLATES_ROOT, TEMPLATES_V3_ROOT
from src.datagen.templates.export import SOURCES
from src.datagen.templates.variants import (
    MULTIPERSON, NEW_PII, OLD_PII, PII_SETS, VARIANTS, build, check, finalize, pii_set_root,
)

app = typer.Typer(add_completion=False)
OUT_ROOT_BY_VARIANT = MappingProxyType({MULTIPERSON: TEMPLATES_MULTIPERSON_ROOT})
# The first templates for the old PII set, v3 for the new one.
IN_ROOT_BY_PII_SET = MappingProxyType({OLD_PII: TEMPLATES_ROOT, NEW_PII: TEMPLATES_V3_ROOT})
MAX_PROBLEMS = 20
PII_HELP = "old_pii (the 19 v1 types, from v1) or new_pii (plus the seven v2 training-view types, from v3)."
IN_ROOT_HELP = "Defaults to v1 for old_pii and v3 for new_pii."


def _roots(variant: str, pii_set: str, source: str, in_root: Path | None, out_root: Path | None) -> tuple[Path, Path]:
    """The input and output template roots."""
    check_choice(variant, VARIANTS, "--variant")
    check_choice(pii_set, PII_SETS, "--pii")
    check_choice(source, SOURCES, "--source")
    return in_root or IN_ROOT_BY_PII_SET[pii_set], out_root or OUT_ROOT_BY_VARIANT[variant]


@app.command("build")
def build_command(
    variant: str = typer.Option(..., "--variant", help="multiperson."),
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
    roots = _roots(variant, pii_set, source, in_root, out_root)
    checked, bad, problems = check(variant, pii_set, source, *roots, workers=workers)
    echo_lines(problems[:MAX_PROBLEMS])
    typer.echo(f"{variant}/{pii_set}/{source}: {checked:,} rows checked, {bad:,} with problems")
    exit_if(bad or problems)
    typer.echo("all invariants hold")


if __name__ == "__main__":
    app()
