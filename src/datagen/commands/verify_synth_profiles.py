"""Verify the properties of a built profile set as a whole that the per-record self-check cannot answer: uniqueness of
the rarely-colliding fields, format diversity of `shape_signature`, names against the pack, per-country coverage."""

from pathlib import Path

import typer

from src.datagen.commands._cli import echo_lines
from src.datagen.synth_profiles.constants import DEFAULT_PACK_DIR
from src.datagen.synth_profiles.set_checks import verify_set

app = typer.Typer(add_completion=False)
SHAPE_FIELDS = "phone_number,credit_card_number,date_of_birth,email,postcode,national_id,iban,mac_address"


@app.command()
def main(
    root: Path = typer.Argument(..., help="Build root, containing jsonl/ and manifest.json."),
    shape_fields: str = typer.Option(SHAPE_FIELDS, help="Comma-separated fields to measure shape diversity on."),
    pack_dir: Path = typer.Option(DEFAULT_PACK_DIR, help="The pack the set was built from; names are checked."),
) -> None:
    """Report uniqueness, shape diversity and coverage; exit non-zero on a failed threshold."""
    fields = [name for name in shape_fields.split(",") if name]
    failures = verify_set(root, shape_fields=fields, pack_dir=pack_dir, echo=typer.echo)
    if failures:
        typer.echo("\nFAILED:")
        echo_lines(f"  {failure}" for failure in failures)
        raise typer.Exit(code=1)
    typer.echo("\nall checks passed")


if __name__ == "__main__":
    app()
