"""Rebuild the e-mail column of a built profile set and settle who gets which handle (the e-mail
contention pass of `docs/datagen/profiles.md`); the engine is `src/edit_regen/datagen/synth_profiles/email_allocation.py`.

    python -m src.edit_regen.datagen.commands.rewrite_profile_emails --root /data2/bartekmarek/PII_screp/synth_profiles_regen --report-only
    python -m src.edit_regen.datagen.commands.rewrite_profile_emails --root /data2/bartekmarek/PII_screp/synth_profiles_regen --write
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.edit_regen.datagen.common.env import load_project_env

load_project_env()

from src.edit_regen.datagen.synth_profiles import email_allocation  # noqa: E402
from src.edit_regen.datagen.synth_profiles.constants import (  # noqa: E402
    DEFAULT_OUT_ROOT,
    DEFAULT_PACK_DIR,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Option(DEFAULT_OUT_ROOT, help="Build root holding jsonl/, parquet/ and manifest.json."),
    pack: Path = typer.Option(DEFAULT_PACK_DIR, help="Resource pack holding email_shapes.json."),
    workers: int = typer.Option(64, help="Processes for the plan and write stages."),
    write: bool = typer.Option(False, "--write/--report-only", help="Actually rewrite the shards."),
    sample: int = typer.Option(80_000, help="Addresses to classify for the report."),
    keep_suffix: str = typer.Option("_v2", help="Suffix the replaced directories are kept under."),
) -> None:
    """Rebuild every address, resolve contention, and score the result against the reference."""
    email_allocation.rewrite(
        root, pack, workers=workers, write=write, sample=sample, keep_suffix=keep_suffix, echo=typer.echo
    )


if __name__ == "__main__":
    app()
