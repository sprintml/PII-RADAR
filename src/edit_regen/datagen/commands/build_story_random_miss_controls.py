"""Two rewrites of the original Long Stories (Short) stories that replace the known PII at random, missing as often as
PII-RADAR does over all PII types together.

Every story holds each of its 5 profile values (full name, e-mail, phone, card number, IP address) exactly once, where
the template has [NAME], [EMAIL], [PHONE], [CREDIT_CARD] and [IP]. We count the values PII-RADAR left whole in its
output (pii_masker's `nemotron_english.regen_new_better.jsonl`), then leave exactly that many values, chosen at random
among all stories and types. Every other value is replaced by:

- `faker`: a default Faker value of that type (first name of the story's sex; IPv6 for an IPv6 original);
- `mixed_profiles`: the value of that type from the profile PII-RADAR drew for another story, a different story per
  type; the name comes from a profile of the story's sex.

Nothing else changes (pronouns stay as written). Writes `data/scrubbed/external/long_stories_english.<tag>.jsonl`.

    .venv/bin/python -m src.edit_regen.datagen.commands.build_story_random_miss_controls --variant faker
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

import numpy as np
import typer
from faker import Faker

from src.edit_regen.datagen.commands.build_story_replacement_controls import (
    LEDGER,
    LOCALE,
    PROFILES,
    SOURCE_STEM,
    SOURCE_TAG,
    STEM,
    STORIES_DIR,
    STORY_PROFILES,
    apply_spans,
    donor_values,
    faker_value,
    occurrences,
    parse_profile,
)
from src.edit_regen.datagen.common.jsonl import read_jsonl, write_jsonl

TAG_BY_VARIANT: Final = MappingProxyType(
    {"faker": "radar_miss_rate_faker_values", "mixed_profiles": "radar_miss_rate_mixed_profiles"}
)
# The PII types each story template holds exactly once.
TYPES: Final = ("name", "email", "phone_number", "credit_card_number", "ip_address")
MISSED_COLUMN: Final = "missed_types"

app = typer.Typer(add_completion=False)


@app.command()
def main(
    variant: Annotated[str, typer.Option(help=f"One of {sorted(TAG_BY_VARIANT)}.")],
    seed: Annotated[int, typer.Option(help="Seed for the missed stories, Faker and the donor draws.")] = 20261107,
    stories_dir: Annotated[Path, typer.Option(help="Where PII-RADAR's story file is read.")] = STORIES_DIR,
    out_dir: Annotated[Path, typer.Option(help="Where the control file is written.")] = STORIES_DIR,
    story_profiles_path: Annotated[
        Path, typer.Option("--story-profiles", help="The contact profiles the stories were filled from.")
    ] = STORY_PROFILES,
) -> None:
    """Write one random-miss rewrite of the stories."""
    if variant not in TAG_BY_VARIANT:
        raise typer.BadParameter(f"variant must be one of {sorted(TAG_BY_VARIANT)}")
    output = out_dir / f"{STEM}.{TAG_BY_VARIANT[variant]}.jsonl"
    if output.exists():
        raise typer.BadParameter(f"{output} exists; delete it first to rebuild")
    radar = list(read_jsonl(stories_dir / f"{SOURCE_STEM}.{SOURCE_TAG}.jsonl"))
    story_profiles = {p["profile_id"]: p for p in read_jsonl(story_profiles_path)}
    profiles = [story_profiles[r["user_id"]] for r in radar]
    radar_profiles = [parse_profile(json.loads(r[PROFILES])[0]) for r in radar]
    rng = np.random.default_rng(seed)
    missed_by_radar = {t: sum(p[t] in r["scrubbed_text"] for r, p in zip(radar, profiles)) for t in TYPES}
    slots = [(index, t) for index in range(len(radar)) for t in TYPES]
    picked = rng.choice(len(slots), size=sum(missed_by_radar.values()), replace=False)
    missed = {slots[int(i)] for i in picked}
    index_by_sex = {
        sex: np.flatnonzero([p["sex"] == sex for p in radar_profiles]) for sex in {p["sex"] for p in radar_profiles}
    }
    fake = Faker(LOCALE)
    rows, left = [], Counter()
    for index, (record, profile) in enumerate(zip(radar, profiles, strict=True)):
        text = record["text"]
        replaced = [t for t in TYPES if (index, t) not in missed]
        if variant == "faker":
            fake.seed_instance(seed + index)
            new_by_kind = {t: faker_value(fake, t, profile[t], profile["sex"]) for t in replaced}
        else:
            new_by_kind = donor_values(
                radar_profiles, index_by_sex, rng, index=index, kinds=replaced, sex=profile["sex"]
            )
        spans = []
        for t in replaced:
            found = occurrences(text, profile[t])
            if len(found) != 1:
                raise ValueError(f"{record['user_id']}: {t} occurs {len(found)} times, expected once")
            spans.append((found[0], found[0] + len(profile[t]), t))
        scrubbed = apply_spans(text, sorted(spans), new_by_kind)
        left.update(t for t in TYPES if profile[t] in scrubbed)
        ledger = [{"original": profile[t], "replacement": new_by_kind[t]} for t in replaced]
        rows.append(
            {
                "user_id": record["user_id"],
                "template": record["template"],
                "text": text,
                "scrubbed_text": scrubbed,
                LEDGER: json.dumps(ledger),
                MISSED_COLUMN: json.dumps([t for t in TYPES if t not in replaced]),
            }
        )
    write_jsonl(rows, output)
    typer.echo(f"stories {len(rows)}; whole values PII-RADAR left, by type: {missed_by_radar}")
    typer.echo(f"whole values left in this rewrite, by type: {dict(left)}")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    app()
