"""Verified phone-prefix tables for every region a profile set names, merged with a pack's existing table.

The resource pack only verifies prefixes for countries with a postal registry; the Mockaroo export names 242 regions.
The merged table is written next to the pack's, leaving the pack itself untouched so the synth build stays reproducible.
"""

import json
from pathlib import Path

import phonenumbers
import typer

from src.datagen.synth_profiles.phones import (
    MAX_PREFIXES_PER_REGION, PREFIX_SEARCH_ATTEMPTS, build_prefix_tables, capacity,
)
from src.datagen.synth_profiles.resources_build import write_phones

app = typer.Typer(add_completion=False)


@app.command()
def main(
    regions_from: Path = typer.Option(..., help="A profile-set manifest.json whose count_by_region lists the regions."),
    base: Path = typer.Option(..., help="An existing phones.json; its regions are copied, not rebuilt."),
    out: Path = typer.Option(..., help="Where the merged table is written."),
    seed: int = typer.Option(0, help="Fixes the prefix search."),
    workers: int = typer.Option(48),
    prefix_limit: int = typer.Option(MAX_PREFIXES_PER_REGION, help="Verified prefixes per region."),
    attempts: int = typer.Option(
        PREFIX_SEARCH_ATTEMPTS, help="Random nationals per number length; raise it for single-area-code territories."
    ),
    rebuild_all: bool = typer.Option(
        False, help="Rebuild the base regions too (the current search mixes line types; older tables may not)."
    ),
) -> None:
    """Build tables for the regions `base` lacks (or all of them) and write the union to `out`."""
    prefixes_by_region: dict[str, list[str]] = json.loads(base.read_text(encoding="utf-8"))
    counts = json.loads(regions_from.read_text(encoding="utf-8")).get("count_by_region")
    if not isinstance(counts, dict):
        raise TypeError(f"{regions_from} has no 'count_by_region' map")
    wanted = sorted(counts)
    unsupported = [r for r in wanted if r not in phonenumbers.SUPPORTED_REGIONS]
    supported = [r for r in wanted if r in phonenumbers.SUPPORTED_REGIONS]
    missing = [r for r in supported if rebuild_all or r not in prefixes_by_region]
    typer.echo(f"{len(wanted)} regions wanted, {len(prefixes_by_region)} in base, {len(missing)} to build")
    if unsupported:
        typer.echo(f"  unknown to phonenumbers, skipped: {' '.join(unsupported)}")
    results = build_prefix_tables(missing, seed=seed, limit=prefix_limit, attempts=attempts,
                                  processes=min(workers, max(len(missing), 1)))
    empty = sorted(region for region, prefixes in results if not prefixes)
    built = {region: prefixes for region, prefixes in results if prefixes}
    prefixes_by_region.update(built)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_regions = write_phones(out, prefixes_by_region)
    typer.echo(f"wrote {n_regions} regions to {out}")
    if empty:
        typer.echo(f"  no owned prefixes (parent numbering plan), left out: {' '.join(empty)}")
    for region, prefixes in sorted(built.items(), key=lambda item: len(item[1]))[:10]:
        typer.echo(f"  {region}: {len(prefixes)} prefixes, capacity {capacity(prefixes):,}")


if __name__ == "__main__":
    app()
