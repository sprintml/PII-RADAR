"""Verify a built profile set for the properties of the set as a whole that the per-record self-check
cannot answer: uniqueness of the rarely-colliding fields (e-mail, username, IBAN, national ids), format
diversity of `shape_signature` (digits to `D`, letters to `A`), names against the pack, and per-country
coverage; the checks are `src/edit_regen/datagen/synth_profiles/set_checks.py`.

    python -m src.edit_regen.datagen.commands.verify_synth_profiles /data2/bartekmarek/PII_screp/synth_profiles
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.synth_profiles.constants import DEFAULT_PACK_DIR
from src.edit_regen.datagen.synth_profiles.set_checks import verify_set

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Argument(
        ..., help="Build root, containing jsonl/ and manifest.json."
    ),
    shape_fields: str = typer.Option(
        "phone_number,credit_card_number,date_of_birth,email,postcode,national_id,iban,mac_address",
        help="Comma-separated fields to measure shape diversity on.",
    ),
    pack_dir: Path = typer.Option(DEFAULT_PACK_DIR, help="The pack the set was built from; names are checked against it."),
) -> None:
    """Report uniqueness, shape diversity and coverage; exit non-zero on a failed threshold."""
    failures = verify_set(
        root, shape_fields=[name for name in shape_fields.split(",") if name], pack_dir=pack_dir, echo=typer.echo
    )
    if failures:
        typer.echo("\nFAILED:")
        for failure in failures:
            typer.echo(f"  {failure}")
        raise typer.Exit(code=1)
    typer.echo("\nall checks passed")


if __name__ == "__main__":
    app()
