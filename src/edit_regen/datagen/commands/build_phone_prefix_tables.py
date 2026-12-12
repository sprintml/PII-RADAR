"""Verified phone-prefix tables for every region a profile set names, merged with a pack's existing table.

The resource pack only verifies prefixes for countries with a postal registry; the Mockaroo export
names 242 regions. This builds the missing ones with the same exhaustive check and writes one merged
`phones.json` next to the pack's, leaving the pack itself untouched so the synth build stays reproducible.

    python -m src.edit_regen.datagen.commands.build_phone_prefix_tables \\
        --regions-from /storage4/multimodal_memorization/ReGen/mockaroo_profiles/manifest.json \\
        --base /data2/bartekmarek/PII_screp/synth_profiles_regen/pack/phones.json \\
        --out /data2/bartekmarek/PII_screp/synth_profiles_regen/pack/phones_all_regions.json
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import phonenumbers
import typer

from src.edit_regen.datagen.synth_profiles.phones import (
    MAX_PREFIXES_PER_REGION,
    PREFIX_SEARCH_ATTEMPTS,
    build_prefix_table,
    capacity,
)

app = typer.Typer(add_completion=False)

REGION_COUNTS_KEY = "count_by_region"


def _prefix_worker(args: tuple[str, int, int, int]) -> tuple[str, list[str]]:
    region, seed, limit, attempts = args
    return region, list(build_prefix_table(region, seed=seed, limit=limit, attempts=attempts))


def _regions_from_manifest(path: Path) -> list[str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    counts = manifest.get(REGION_COUNTS_KEY)
    if not isinstance(counts, dict):
        raise TypeError(f"{path} has no {REGION_COUNTS_KEY!r} map")
    return sorted(counts)


@app.command()
def main(
    regions_from: Path = typer.Option(..., help="A profile-set manifest.json whose count_by_region lists the regions."),
    base: Path = typer.Option(..., help="An existing phones.json; its regions are copied, not rebuilt."),
    out: Path = typer.Option(..., help="Where the merged table is written."),
    seed: int = typer.Option(0, help="Fixes the prefix search."),
    workers: int = typer.Option(48),
    prefix_limit: int = typer.Option(MAX_PREFIXES_PER_REGION, help="Verified prefixes per region."),
    attempts: int = typer.Option(
        PREFIX_SEARCH_ATTEMPTS, help="Random nationals sampled per number length; raise it for single-area-code territories."
    ),
    rebuild_all: bool = typer.Option(
        False, help="Rebuild the base regions too (the current search mixes line types; older tables may not)."
    ),
) -> None:
    """Build tables for the regions `base` lacks (or all of them) and write the union to `out`."""
    prefixes_by_region: dict[str, list[str]] = json.loads(base.read_text(encoding="utf-8"))
    wanted = _regions_from_manifest(regions_from)
    unsupported = [r for r in wanted if r not in phonenumbers.SUPPORTED_REGIONS]
    missing = [
        r
        for r in wanted
        if (rebuild_all or r not in prefixes_by_region) and r in phonenumbers.SUPPORTED_REGIONS
    ]
    typer.echo(f"{len(wanted)} regions wanted, {len(prefixes_by_region)} in base, {len(missing)} to build")
    if unsupported:
        typer.echo(f"  unknown to phonenumbers, skipped: {' '.join(unsupported)}")

    with mp.Pool(min(workers, max(len(missing), 1))) as pool:
        results = pool.map(_prefix_worker, [(r, seed, prefix_limit, attempts) for r in missing])
    empty = sorted(region for region, prefixes in results if not prefixes)
    built = {region: prefixes for region, prefixes in results if prefixes}
    prefixes_by_region.update(built)

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {region: list(prefixes) for region, prefixes in sorted(prefixes_by_region.items())}
    out.write_text(json.dumps(payload, indent=0, sort_keys=True), encoding="utf-8")
    typer.echo(f"wrote {len(payload)} regions to {out}")
    if empty:
        typer.echo(f"  no owned prefixes (parent numbering plan), left out: {' '.join(empty)}")
    smallest = sorted(built.items(), key=lambda item: len(item[1]))[:10]
    for region, prefixes in smallest:
        typer.echo(f"  {region}: {len(prefixes)} prefixes, capacity {capacity(prefixes):,}")


if __name__ == "__main__":
    app()
