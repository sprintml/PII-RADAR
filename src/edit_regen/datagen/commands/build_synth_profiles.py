"""Generate the synthetic profile set; every record is validated before it is written, so a non-zero reported
`defect_density` means a generator bug or a moved checksum and the build should not be used until explained.

    # Smoke build.
    python -m src.edit_regen.datagen.commands.build_synth_profiles --n-records 10000 --num-shards 4 --workers 4
    # Full build.
    python -m src.edit_regen.datagen.commands.build_synth_profiles --n-records 10000000 --num-shards 512 --workers 96
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.build import (
    build_shards,
    defect_density,
    manifest_for,
    plan_allocation,
)
from src.edit_regen.datagen.synth_profiles.constants import (
    DEFAULT_N_RECORDS,
    DEFAULT_NUM_SHARDS,
    DEFAULT_OUT_ROOT,
    DEFAULT_PACK_DIR,
    DEFAULT_SEED,
)
from src.edit_regen.datagen.synth_profiles.record import BuildConfig
from src.edit_regen.datagen.synth_profiles.resources import Resources
from src.edit_regen.datagen.synth_profiles.writer import MANIFEST_FILE, write_manifest

app = typer.Typer(add_completion=False)


@app.command()
def main(
    n_records: int = typer.Option(DEFAULT_N_RECORDS, help="Total records to generate."),
    num_shards: int = typer.Option(DEFAULT_NUM_SHARDS, help="Output shards."),
    shard_index: int = typer.Option(
        -1, help="Build only this shard; -1 builds all of them."
    ),
    workers: int = typer.Option(96, help="Worker processes."),
    seed: int = typer.Option(
        DEFAULT_SEED, help="Build seed. Fixes every value in the output."
    ),
    reference_date: str = typer.Option(
        "2026-08-31", help="Date ages and card expiries are relative to."
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT_ROOT, help="Output root."),
    pack_dir: Path = typer.Option(DEFAULT_PACK_DIR, help="Resource pack."),
    self_check: bool = typer.Option(
        True, help="Validate every record before writing it."
    ),
    region: list[str] = typer.Option(
        [], "--region", help="Build only these ISO alpha-2 countries (repeatable); all usable ones by default."
    ),
    tier_shares: bool = typer.Option(
        True, help="Split records by tier share first; off weights countries by log-population alone."
    ),
) -> None:
    """Build the set, then report the country mix and the defect density."""
    regions = tuple(sorted(set(region))) or None
    resources = Resources(pack_dir)
    allocation = plan_allocation(resources, n_records, regions=regions, tier_shares=tier_shares)
    typer.echo(
        f"{allocation.total:,} records across {len(allocation.count_by_region)} countries, "
        f"{num_shards} shards, self-check {'on' if self_check else 'OFF'}"
    )

    config = BuildConfig(seed=seed, reference_date=date.fromisoformat(reference_date), n_records=n_records)
    total = build_shards(
        out_dir,
        [shard_index] if shard_index >= 0 else range(num_shards),
        num_shards=num_shards,
        pack_dir=pack_dir,
        config=config,
        regions=regions,
        tier_shares=tier_shares,
        self_check=self_check,
        workers=workers,
    )
    manifest = manifest_for(
        config,
        allocation,
        total,
        num_shards=num_shards,
        pack_dir=pack_dir,
        self_check=self_check,
        tier_shares=tier_shares,
    )
    if shard_index < 0:
        write_manifest(out_dir / MANIFEST_FILE, manifest)

    density = defect_density(total.status_counts)
    typer.echo(f"wrote {total.n_records:,} records to {out_dir}")
    typer.echo(f"  rebuilt {total.n_rebuilt:,} records after a failed self-check")
    typer.echo(f"  nulled fields: {manifest['nulled_fields'] or 'none'}")
    typer.echo(f"  status counts: {manifest['status_counts']}")
    typer.echo(f"  defect_density: {density:.6f}")
    if self_check and density > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
