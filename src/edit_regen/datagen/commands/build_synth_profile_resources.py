"""Build, once, the resource pack the synthetic profile generator memory-maps (the GeoNames postal stream, the
per-country name pools and the phone-prefix verification); the capability table printed at the end states
which countries can support which fields, so read it before a full build.

    python -m src.edit_regen.datagen.commands.build_synth_profile_resources --out /data2/bartekmarek/PII_screp/synth_profiles/pack
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import typer

from src.edit_regen.datagen.pii_quality import gazetteers
from src.edit_regen.datagen.pii_quality.checks.identifiers import STDNUM_MODULES_BY_KIND_REGION
from src.edit_regen.datagen.synth_profiles import emails, identifiers, resources_build, tables
from src.edit_regen.datagen.synth_profiles.constants import DEFAULT_PACK_DIR, DEFAULT_SEED
from src.edit_regen.datagen.synth_profiles.phones import MAX_PREFIXES_PER_REGION, build_prefix_table
from src.edit_regen.datagen.synth_profiles.resources import EMAIL_MIX_FILE

SHAPES_FILE = "identifier_shapes.json"

app = typer.Typer(add_completion=False)


def _name_source_label(summary: dict | None) -> str:
    """`name_registry:pl_pesel` when both pools share a source, `given|family` otherwise, `none` when uncovered."""
    if not summary:
        return "none"
    given, family = str(summary["given_source"]), str(summary["family_source"])
    return given if given == family else f"{given}|{family}"


def _prefix_worker(args: tuple[str, int, int]) -> tuple[str, list[str]]:
    region, seed, limit = args
    return region, list(build_prefix_table(region, seed=seed, limit=limit))


def _shape_worker(args: tuple[str, int]) -> tuple[str, dict | None]:
    module_name, seed = args
    shape = identifiers.probe_module_shape(module_name, seed=seed)
    if shape is None:
        return module_name, None
    return module_name, identifiers.shapes_as_dict({module_name: shape})[module_name]


@app.command()
def main(
    out: Path = typer.Option(
        DEFAULT_PACK_DIR, help="Directory to write the pack into."
    ),
    seed: int = typer.Option(
        DEFAULT_SEED, help="Build seed; fixes the phone prefix search."
    ),
    workers: int = typer.Option(
        48, help="Processes for the phone-prefix verification."
    ),
    prefix_limit: int = typer.Option(
        MAX_PREFIXES_PER_REGION, help="Verified phone prefixes per region."
    ),
    skip_geo: bool = typer.Option(
        False, help="Reuse the geo tables already in the pack."
    ),
    skip_phones: bool = typer.Option(
        False, help="Reuse the phone table already in the pack."
    ),
    skip_shapes: bool = typer.Option(
        False, help="Reuse the identifier shapes already in the pack."
    ),
) -> None:
    """Build every table the generator needs, then print the per-country capability report."""
    out.mkdir(parents=True, exist_ok=True)
    missing = [name for name, present in gazetteers.available().items() if not present]
    if missing:
        raise typer.BadParameter(
            f"reference sets missing: {missing}. Run python -m src.edit_regen.datagen.commands.fetch_pii_reference_data --what all first."
        )

    if skip_geo and (out / resources_build.GEO_DIR).exists():
        counts_by_region = {
            path.stem: 0 for path in (out / resources_build.GEO_DIR).glob("*.feather")
        }
        typer.echo(f"geo: reusing {len(counts_by_region)} country tables")
    else:
        typer.echo("geo: streaming the GeoNames postal dump (a few minutes)")
        counts_by_region = resources_build.build_geo_tables(out)
        typer.echo(
            f"geo: {len(counts_by_region)} countries, {sum(counts_by_region.values()):,} usable rows"
        )

    postal_regions = resources_build.postal_regions_on_disk()
    regions = sorted(set(postal_regions) | set(counts_by_region))
    typer.echo(f"regions: {len(regions)} with a postal registry on disk")

    typer.echo("names: building per-country pools (registers, curated lists, names-dataset fallback)")
    name_summary = resources_build.build_name_pools(out, regions=regions)
    typer.echo(f"names: {len(name_summary)} countries covered")

    if skip_phones and (out / resources_build.PHONES_FILE).exists():
        prefixes_by_region = json.loads(
            (out / resources_build.PHONES_FILE).read_text(encoding="utf-8")
        )
        typer.echo(f"phones: reusing {len(prefixes_by_region)} region tables")
    else:
        typer.echo(f"phones: verifying prefixes exhaustively on {workers} processes")
        with mp.Pool(workers) as pool:
            results = pool.map(
                _prefix_worker, [(r, seed, prefix_limit) for r in regions]
            )
        prefixes_by_region = {
            region: prefixes for region, prefixes in results if prefixes
        }
        resources_build.write_phones(out, prefixes_by_region)
        typer.echo(f"phones: {len(prefixes_by_region)} regions verified")

    if skip_shapes and (out / SHAPES_FILE).exists():
        shape_payload = json.loads((out / SHAPES_FILE).read_text(encoding="utf-8"))
        typer.echo(f"identifiers: reusing {len(shape_payload)} module shapes")
    else:
        module_names = sorted(
            {
                f"{region.lower()}.{name}"
                for (_, region), names in STDNUM_MODULES_BY_KIND_REGION.items()
                for name in names
            }
        )
        typer.echo(
            f"identifiers: probing {len(module_names)} stdnum modules for generation parameters"
        )
        with mp.Pool(workers) as pool:
            probed = pool.map(_shape_worker, [(name, seed) for name in module_names])
        shape_payload = {name: row for name, row in probed if row is not None}
        (out / SHAPES_FILE).write_text(
            json.dumps(shape_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        ungeneratable = [name for name, row in probed if row is None]
        typer.echo(
            f"identifiers: {len(shape_payload)}/{len(module_names)} generatable; skipped {ungeneratable}"
        )

    typer.echo("occupations: reading the O*NET dump")
    n_occupations = resources_build.build_occupations(out)
    typer.echo(f"occupations: {n_occupations:,} titles")

    typer.echo("emails: slicing the measured name-to-address reference")
    domains = sorted(
        set(tables.GLOBAL_EMAIL_DOMAINS)
        | {
            domain
            for group in tables.EMAIL_DOMAINS_BY_REGION.values()
            for domain in group
        }
    )
    mix_payload = emails.build_email_mix(domains)
    (out / EMAIL_MIX_FILE).write_text(
        json.dumps(mix_payload, indent=1, sort_keys=True), encoding="utf-8"
    )
    typer.echo(
        f"emails: {len(mix_payload['shape'])} (region, domain-class) cells "
        f"over {len(domains)} domains"
    )

    capability_by_region = {
        region: {
            "postcodes": counts_by_region.get(region, 0),
            "names": min(
                int(name_summary.get(region, {}).get("given", 0)),
                int(name_summary.get(region, {}).get("family", 0)),
            ),
            "name_source": _name_source_label(name_summary.get(region)),
            "phone_capacity": len(prefixes_by_region.get(region, [])) * 10_000,
            "language": tables.LANGUAGE_BY_REGION.get(region, "en"),
        }
        for region in regions
    }
    resources_build.write_capabilities(out, capability_by_region)
    (out / resources_build.MANIFEST_FILE).write_text(
        json.dumps(
            {"seed": seed, "prefix_limit": prefix_limit, "n_regions": len(regions)},
            indent=2,
        ),
        encoding="utf-8",
    )

    typer.echo("\ncc   postcodes    names  phone-capacity  name-source")
    for region in sorted(
        capability_by_region, key=lambda r: -capability_by_region[r]["postcodes"]
    ):
        row = capability_by_region[region]
        typer.echo(
            f"{region:4} {row['postcodes']:9,} {row['names']:8,} {row['phone_capacity']:15,}  {row['name_source']}"
        )


if __name__ == "__main__":
    app()
