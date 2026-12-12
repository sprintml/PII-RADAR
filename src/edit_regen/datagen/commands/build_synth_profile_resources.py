"""Build, once, the resource pack the synthetic profile generator memory-maps (the GeoNames postal stream, the
per-country name pools and the phone-prefix verification); the capability table printed at the end states
which countries can support which fields, so read it before a full build.

    python -m src.edit_regen.datagen.commands.build_synth_profile_resources --out /data2/bartekmarek/PII_screp/synth_profiles/pack
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.pii_quality import gazetteers
from src.edit_regen.datagen.synth_profiles.constants import DEFAULT_PACK_DIR, DEFAULT_SEED
from src.edit_regen.datagen.synth_profiles.phones import MAX_PREFIXES_PER_REGION
from src.edit_regen.datagen.synth_profiles.resources_build import build_pack

app = typer.Typer(add_completion=False)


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
    build_pack(
        out,
        seed=seed,
        workers=workers,
        prefix_limit=prefix_limit,
        skip_geo=skip_geo,
        skip_phones=skip_phones,
        skip_shapes=skip_shapes,
        echo=typer.echo,
    )


if __name__ == "__main__":
    app()
