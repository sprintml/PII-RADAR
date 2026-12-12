"""Build the Nemotron standalone contact-profile set (name, e-mail, phone, credit card, IP).

The set is the profile pool of Long Stories (Short): its stories are filled from it, so the files are named
after that corpus (`long_stories_english.*`), while each profile keeps `source: nemotron`, its origin.

Names, e-mails and phones come from `nvidia/Nemotron-PII`, with each name and e-mail taken from one
document so the pairing the profile claims is one the source states. Credit cards are generated with
Faker (Nemotron's own are 90% Luhn-invalid) and IP addresses come from `ai4privacy/pii-masking-300k`
(no benchmark holds 25k globally routable ones); both are flagged per profile in `synthesized`.

    uv run python -m src.edit_regen.datagen.commands.build_nemotron_contact_profiles
    uv run python -m src.edit_regen.datagen.commands.build_nemotron_contact_profiles --n 200 --out-dir /tmp/smoke
"""

import json
from pathlib import Path

import numpy as np
import typer

from src.edit_regen.datagen.openpii_corpus.constants import DATA_UNIVERSE
from src.edit_regen.datagen.openpii_corpus.contact_profiles import (
    DEFAULT_N_PROFILES,
    DEFAULT_PROFILES_DIR,
    validate_profiles,
    write_keyed_profiles,
    write_profiles,
)
from src.edit_regen.datagen.openpii_corpus.nemotron_contact_profiles import (
    DEFAULT_NEMOTRON_POOL_CACHE,
    GROUP,
    NEMOTRON_REPO_ID,
    PII_MASKING_300K_REPO_ID,
    SOURCE,
    load_nemotron_pools,
    nemotron_profiles,
)
from src.edit_regen.datagen.synth_profiles.emails import load_email_mix

app = typer.Typer(add_completion=False)
# The corpus whose stories are filled from these profiles; it names the files written.
CORPUS = "long_stories"


@app.command()
def main(
    n: int = typer.Option(DEFAULT_N_PROFILES, help="Profiles to build."),
    seed: int = typer.Option(
        0, help="Seed for every draw; a fixed seed reproduces the file exactly."
    ),
    pool_cache_path: Path = typer.Option(
        DEFAULT_NEMOTRON_POOL_CACHE,
        help="Where the harvested Nemotron and 300k pools are memoized.",
    ),
    out_dir: Path = typer.Option(
        DEFAULT_PROFILES_DIR, help="Directory for the JSONL, its keyed twin and the metadata."
    ),
) -> None:
    """Build `<out_dir>/long_stories_english.jsonl` plus its keyed `.json` and metadata sidecar."""
    typer.echo(f"loading pools (cache: {pool_cache_path})")
    harvest, ip_pool = load_nemotron_pools(pool_cache_path)
    typer.echo(
        f"{len(harvest.matched_pairs):,} matched pairs, {len(harvest.full_names):,} names, "
        f"{len(harvest.phones):,} phones, {len(ip_pool):,} ip addresses"
    )

    profiles, tally = nemotron_profiles(
        harvest,
        ip_pool,
        n,
        np.random.default_rng(seed),
        GROUP,
        mix=load_email_mix(),
        card_seed=seed,
    )

    name = f"{CORPUS}_{GROUP}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{name}.jsonl"
    write_profiles(profiles, jsonl_path)
    write_keyed_profiles(profiles, out_dir / f"{name}.json")

    derived = tally.synthesized_by_field.get("email", 0)
    metadata = {
        "name": name,
        "source": SOURCE,
        "group": GROUP,
        "data_universe": DATA_UNIVERSE,
        "n_profiles": len(profiles),
        "seed": seed,
        "identity_repo_id": NEMOTRON_REPO_ID,
        "ip_repo_id": PII_MASKING_300K_REPO_ID,
        "card_source": "faker",
        "n_matched_pairs_available": len(harvest.matched_pairs),
        "n_emails_stated_by_source": len(profiles) - derived,
        "n_emails_name_derived": derived,
        "count_by_locale": dict(harvest.count_by_locale),
        **tally.as_dict(),
    }
    (out_dir / f"{name}.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = validate_profiles(jsonl_path)
    typer.echo(f"wrote {len(profiles):,} profiles to {jsonl_path} and {name}.json")
    typer.echo(
        f"e-mails: {metadata['n_emails_stated_by_source']:,} stated by Nemotron, "
        f"{derived:,} name-derived"
    )
    if tally.rejected_by_reason:
        typer.echo(f"passed over: {tally.rejected_by_reason}")
    if not report["passed"]:
        typer.echo(f"VALIDATION FAILED: {report['failures'][:5]}")
        raise typer.Exit(code=1)
    typer.echo("validation passed")


if __name__ == "__main__":
    app()
