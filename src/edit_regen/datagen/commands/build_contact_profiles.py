"""Build one of the four `{openpii, privasis} x {english, non_english}` standalone contact-profile sets (e-mail,
name, IP, credit card, phone). OpenPII sets synthesize identities from the cleaned per-language pools; Privasis sets
take them from Privasis-Zero, drawing the missing card and any recycled phone from the OpenPII pools. IP addresses
are always synthesized, since no source carries them with any diversity.

    uv run python -m src.edit_regen.datagen.commands.build_contact_profiles --source openpii --group english
    uv run python -m src.edit_regen.datagen.commands.build_contact_profiles --source privasis --group non_english
"""

from pathlib import Path

import numpy as np
import typer

from src.edit_regen.datagen.common.env import DATA_UNIVERSE
from src.edit_regen.datagen.common.paths import PROFILES_DIR
from src.edit_regen.datagen.openpii_corpus.constants import (
    ALL_LANGUAGES,
    DEFAULT_ATTRIBUTES_PATH,
    DEFAULT_PRIVASIS_DIR,
    ENGLISH_LANGUAGES,
    NON_ENGLISH_LANGUAGES,
)
from src.edit_regen.datagen.openpii_corpus.contact_profiles import DEFAULT_N_PROFILES, write_profile_set
from src.edit_regen.datagen.openpii_corpus.openpii_contact_profiles import (
    DEFAULT_CONTACT_POOL_CACHE,
    load_contact_pools,
    openpii_profiles,
    pooled_fallback,
)
from src.edit_regen.datagen.openpii_corpus.privasis_contact_profiles import load_privasis_profiles, privasis_profiles

SOURCES = ("openpii", "privasis")
GROUPS = ("english", "non_english")
LANGUAGES_BY_GROUP = {
    "english": ENGLISH_LANGUAGES,
    "non_english": NON_ENGLISH_LANGUAGES,
}
# Privasis-Zero has no language column: "English" is the citizenship cut (UK/US) and
# "non-English" the native-language complement, matching the built privasis_* document corpora.
PRIVASIS_INPUT_BY_GROUP = {
    "english": "english_citizenship_60k.json",
    "non_english": "non_english_60k.json",
}
# Cleaning rules for the Privasis identity fields; "en" forces ASCII names, "any" accepts all scripts.
PRIVASIS_LANGUAGE_BY_GROUP = {"english": "en", "non_english": "any"}

app = typer.Typer(add_completion=False)


@app.command()
def main(
    source: str = typer.Option(..., help=f"Identity source, one of {list(SOURCES)}."),
    group: str = typer.Option(..., help=f"Language group, one of {list(GROUPS)}."),
    n: int = typer.Option(DEFAULT_N_PROFILES, help="Profiles to build."),
    seed: int = typer.Option(
        0, help="Seed for every draw; a fixed seed reproduces the file exactly."
    ),
    attributes_path: Path = typer.Option(
        DEFAULT_ATTRIBUTES_PATH,
        help="OpenPII attribute pools, the source of every pool-drawn value.",
    ),
    pool_cache_path: Path = typer.Option(
        DEFAULT_CONTACT_POOL_CACHE, help="Where the cleaned contact pools are memoized."
    ),
    privasis_profiles_path: Path = typer.Option(
        None,
        help="Privasis profiles or raw corpus rows; defaults to the group's 60k sample.",
    ),
    out_dir: Path = typer.Option(
        PROFILES_DIR, help="Directory for the JSONL and its metadata."
    ),
) -> None:
    """Build `<out_dir>/<source>_<group>.jsonl` plus its metadata sidecar."""
    if source not in SOURCES:
        raise typer.BadParameter(f"--source must be one of {list(SOURCES)}")
    if group not in GROUPS:
        raise typer.BadParameter(f"--group must be one of {list(GROUPS)}")

    typer.echo(
        f"loading contact pools from {attributes_path} (cache: {pool_cache_path})"
    )
    pool_by_language = load_contact_pools(attributes_path, pool_cache_path)
    rng = np.random.default_rng(seed)

    if source == "openpii":
        languages = LANGUAGES_BY_GROUP[group]
        profiles, tally = openpii_profiles(pool_by_language, languages, n, rng, group)
        input_path = attributes_path
    else:
        input_path = (
            privasis_profiles_path
            or DEFAULT_PRIVASIS_DIR / PRIVASIS_INPUT_BY_GROUP[group]
        )
        typer.echo(f"loading Privasis profiles from {input_path}")
        profile_by_id = load_privasis_profiles(input_path)
        typer.echo(f"{len(profile_by_id):,} candidate profiles")
        # The non-English set backfills from all languages pooled, so filled values stay as varied as the identities.
        fallback = pooled_fallback(
            pool_by_language, ENGLISH_LANGUAGES if group == "english" else ALL_LANGUAGES
        )
        profiles, tally = privasis_profiles(
            profile_by_id, fallback, n, rng, group, PRIVASIS_LANGUAGE_BY_GROUP[group]
        )

    name = f"{source}_{group}"
    metadata = {
        "name": name,
        "source": source,
        "group": group,
        "data_universe": DATA_UNIVERSE,
        "n_profiles": len(profiles),
        "seed": seed,
        "input_path": str(input_path),
        "attributes_path": str(attributes_path),
        **tally.as_dict(),
    }
    out_path = write_profile_set(out_dir, name, profiles, metadata, keyed=False)

    typer.echo(f"wrote {len(profiles):,} profiles to {out_path}")
    typer.echo(f"synthesized fields: {metadata['synthesized_by_field']}")
    if tally.rejected_by_reason:
        typer.echo(f"rejected candidates: {tally.rejected_by_reason}")


if __name__ == "__main__":
    app()
