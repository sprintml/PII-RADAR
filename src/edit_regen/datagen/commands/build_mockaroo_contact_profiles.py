"""Build the Mockaroo contact-profile set: a uniform draw over a Mockaroo profile root, mapped onto the
contact schema (e-mail, name, IP, credit card, phone) that the `openpii_*` and `privasis_*` sets share.
Writes the JSONL, the profile-id-keyed JSON and a metadata sidecar.

    uv run python -m src.edit_regen.datagen.commands.build_mockaroo_contact_profiles \\
        --root /storage4/scronion/dataset_training/mockaroo_profiles
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from src.edit_regen.datagen.openpii_corpus.contact_profiles import (
    DEFAULT_N_PROFILES,
    DEFAULT_PROFILES_DIR,
    write_keyed_profiles,
    write_profiles,
)
from src.edit_regen.datagen.openpii_corpus.mockaroo_contact_profiles import (
    DEFAULT_GROUP,
    SOURCE,
    count_by_region,
    mockaroo_profiles,
    read_mockaroo_rows,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    root: Path = typer.Option(
        ..., help="Mockaroo profile root holding parquet/, jsonl/ and manifest.json."
    ),
    n: int = typer.Option(DEFAULT_N_PROFILES, help="Profiles to build."),
    seed: int = typer.Option(
        0, help="Seed for the draw; a fixed seed reproduces the set exactly."
    ),
    group: str = typer.Option(DEFAULT_GROUP, help="Language-group tag for every profile."),
    out_dir: Path = typer.Option(
        DEFAULT_PROFILES_DIR, help="Directory for the JSONL, the keyed JSON and the metadata."
    ),
) -> None:
    """Build `<out_dir>/mockaroo_<group>.{jsonl,json}` plus its metadata sidecar."""
    typer.echo(f"reading {root}")
    rows = read_mockaroo_rows(root)
    typer.echo(f"{len(rows):,} candidate rows")

    profiles, tally = mockaroo_profiles(rows, n, np.random.default_rng(seed), group)

    name = f"{SOURCE}_{group}"
    jsonl_path = out_dir / f"{name}.jsonl"
    write_profiles(profiles, jsonl_path)
    write_keyed_profiles(profiles, out_dir / f"{name}.json")

    root_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    metadata = {
        "name": name,
        "source": SOURCE,
        "group": group,
        "n_profiles": len(profiles),
        "seed": seed,
        "input_path": str(root),
        # The root states where its own values come from; this build only draws from them.
        "input_rows": root_manifest.get("n_rows"),
        "input_source_root": root_manifest.get("source_root"),
        "count_by_region": count_by_region(rows, profiles),
        **tally.as_dict(),
    }
    (out_dir / f"{name}.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    typer.echo(f"wrote {len(profiles):,} profiles to {jsonl_path} and {name}.json")
    typer.echo(f"languages: {len(tally.profiles_by_language)}; regions: {len(metadata['count_by_region'])}")
    if tally.rejected_by_reason:
        typer.echo(f"passed over: {tally.rejected_by_reason}")


if __name__ == "__main__":
    app()
