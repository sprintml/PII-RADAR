"""Add username, URL, age, passport, country-specific identifiers, one phone and a public IP to the cleaned Mockaroo export, in place.

Shards are rewritten with the new columns and a `provenance` map appended, Mockaroo's eight phone
columns plus `preferred_phone_type` / `phone_extension` are reduced to a single `phone_number`
(`src/edit_regen/datagen/synth_profiles/mockaroo_phones.py`), and the `ip_address` the export nulled is
regenerated (`src/edit_regen/datagen/synth_profiles/mockaroo_ips.py`); `manifest.json` gains an `enrichment`
section. The engine is `src/edit_regen/datagen/synth_profiles/mockaroo_rewrite.py`. The pack supplies the
measured identifier shapes; `--phones` the verified prefix tables, which must cover the
export's regions (`python -m src.edit_regen.datagen.commands.build_phone_prefix_tables`).

    python -m src.edit_regen.datagen.commands.enrich_mockaroo_profiles \\
        --root /storage4/multimodal_memorization/ReGen/mockaroo_profiles \\
        --pack /data2/bartekmarek/PII_screp/synth_profiles_regen/pack \\
        --phones /data2/bartekmarek/PII_screp/synth_profiles_regen/pack/phones_all_regions.json \\
        --avoid /storage4/multimodal_memorization/ReGen/profiles
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.mockaroo_enrich import DEFAULT_REFERENCE_DATE, DEFAULT_SEED
from src.edit_regen.datagen.synth_profiles.mockaroo_rewrite import enrich_root

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Option(
        ..., help="The Mockaroo export root holding parquet/, jsonl/ and manifest.json."
    ),
    pack: Path = typer.Option(..., help="Resource pack with identifier_shapes.json."),
    phones: Path | None = typer.Option(
        None, help="Verified phone-prefix tables (phones.json); defaults to the pack's own, which covers fewer regions."
    ),
    reference_date: str = typer.Option(
        DEFAULT_REFERENCE_DATE.isoformat(), help="Date ages are computed against."
    ),
    seed: int = typer.Option(DEFAULT_SEED),
    workers: int = typer.Option(64),
    chunk_size: int = typer.Option(10_000, help="Rows per worker job."),
    avoid: list[Path] = typer.Option(
        [], help="Other profile roots whose unique-field values must not reappear here."
    ),
    reissue_regenerated: bool = typer.Option(
        False,
        "--reissue-regenerated",
        help="Draw the regenerated and absent phones again from the current tables; kept Mockaroo phones stay. "
        "For applying a rebuilt prefix table to an already consolidated root.",
    ),
) -> None:
    """Enrich every shard in place and record what was added in the manifest."""
    enrich_root(
        root,
        pack,
        phones=phones,
        reference=date.fromisoformat(reference_date),
        seed=seed,
        workers=workers,
        chunk_size=chunk_size,
        avoid=avoid,
        reissue_regenerated=reissue_regenerated,
        echo=typer.echo,
    )


if __name__ == "__main__":
    app()
