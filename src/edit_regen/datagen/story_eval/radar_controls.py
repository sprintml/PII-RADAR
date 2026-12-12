"""What the control rewrites of the Long Stories (Short) stories share: PII-RADAR's output they start from, and the
values they write in place of its own.

PII-RADAR (ReGen) rewrote every story of the corpus, replacing the PII it detected with values of a profile it drew
per story; its file (pii_masker's `nemotron_english.regen_new_better.jsonl`) carries that profile (`regen_profiles`)
and an `original -> replacement` ledger (`regen_replacements`) per story. The controls swap the values, keep the
detections, and are written next to it under the corpus's own name (`long_stories_english.<tag>.jsonl`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from faker import Faker

from ..common.jsonl import read_jsonl
from ..common.paths import PROFILES_DIR, SCRUBBED_DIR

SOURCE_TAG: Final = "regen_new_better"
# regen_train port: pii_masker read these relative to its repo root; they now point at its data directory.
STORIES_DIR: Final = SCRUBBED_DIR / "external"
# pii_masker's files of the Long Stories (Short) corpus keep its stem there, `nemotron_english`.
SOURCE_STEM: Final = "nemotron_english"
# The control files written here are named after the corpus: Long Stories (Short).
STEM: Final = "long_stories_english"
# pii_masker's profiles of the corpus (contact profiles built from nvidia/Nemotron-PII).
STORY_PROFILES: Final = PROFILES_DIR / "nemotron_english.jsonl"
LEDGER: Final = "regen_replacements"
PROFILES: Final = "regen_profiles"
LOCALE: Final = "en_US"
# Story profile field -> PII-RADAR profile field holding the same type. "name" is given and last name joined.
TYPES: Final = ("name", "given_name", "last_name", "email", "phone_number", "credit_card_number", "ip_address")
NAME_TYPES: Final = frozenset({"name", "given_name"})


def radar_file(stories_dir: Path = STORIES_DIR) -> Path:
    """PII-RADAR's rewrite of the stories."""
    return stories_dir / f"{SOURCE_STEM}.{SOURCE_TAG}.jsonl"


def control_file(out_dir: Path, tag: str) -> Path:
    """Where the control rewrite `tag` is written."""
    return out_dir / f"{STEM}.{tag}.jsonl"


def parse_profile(raw: str) -> dict[str, str]:
    """PII-RADAR's `key:value; key:value` profile string as a dict."""
    return dict(part.split(":", 1) for part in raw.split("; "))


@dataclass(frozen=True)
class RadarStories:
    """PII-RADAR's records in file order, the profiles the stories were filled from (by profile id), the profiles
    PII-RADAR drew (parallel to the records), and the story indices per sex of those, the pools donors come from."""

    records: list[dict]
    story_profiles: dict[str, dict]
    radar_profiles: list[dict[str, str]]
    index_by_sex: dict[str, np.ndarray]


def load_radar_stories(stories_dir: Path, story_profiles_path: Path) -> RadarStories:
    records = list(read_jsonl(radar_file(stories_dir)))
    story_profiles = {p["profile_id"]: p for p in read_jsonl(story_profiles_path)}
    radar_profiles = [parse_profile(json.loads(r[PROFILES])[0]) for r in records]
    return RadarStories(
        records=records,
        story_profiles=story_profiles,
        radar_profiles=radar_profiles,
        index_by_sex={
            sex: np.flatnonzero([p["sex"] == sex for p in radar_profiles]) for sex in {p["sex"] for p in radar_profiles}
        },
    )


def faker_value(fake: Faker, kind: str, original: str, sex: str) -> str:
    # PII-RADAR profiles also list other sexes (non-binary, agender, ...); Faker has no first names for them.
    first = {"male": fake.first_name_male, "female": fake.first_name_female}.get(sex, fake.first_name)
    if kind == "name":
        return f"{first()} {fake.last_name()}"
    if kind == "ip_address":
        return fake.ipv6() if ":" in original else fake.ipv4()
    makers = {
        "given_name": first,
        "last_name": fake.last_name,
        "email": fake.email,
        "phone_number": fake.phone_number,
        "credit_card_number": fake.credit_card_number,
    }
    return makers[kind]()


def profile_value(profile: Mapping[str, str], kind: str) -> str:
    return f"{profile['given_name']} {profile['last_name']}" if kind == "name" else profile[kind]


def donor_values(
    profiles: Sequence[Mapping[str, str]],
    index_by_sex: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    *,
    index: int,
    kinds: Sequence[str],
    sex: str,
) -> dict[str, str]:
    """One value per type, each from the PII-RADAR profile of a distinct other story; names from profiles of `sex`."""
    used, chosen = {index}, {}
    for kind in kinds:
        pool = index_by_sex[sex] if kind in NAME_TYPES else np.arange(len(profiles))
        # More distinct candidates than stories already used, so one of them is always new.
        candidates = rng.choice(pool, size=len(TYPES) + 1, replace=False)
        donor = next(int(d) for d in candidates if d not in used)
        used.add(donor)
        chosen[kind] = profile_value(profiles[donor], kind)
    return chosen


def one_donor_values(
    profiles: Sequence[Mapping[str, str]],
    index_by_sex: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    *,
    index: int,
    kinds: Sequence[str],
    sex: str,
) -> dict[str, str]:
    """One value per type, all from the PII-RADAR profile of one other story of `sex`."""
    pool = index_by_sex[sex][index_by_sex[sex] != index]
    if not len(pool):
        raise ValueError(f"story {index} is the only one with sex {sex!r}; no other profile to draw from")
    donor = profiles[int(rng.choice(pool))]
    return {kind: profile_value(donor, kind) for kind in kinds}


def occurrences(text: str, value: str) -> list[int]:
    """Start of every non-overlapping occurrence of `value` in `text`."""
    return [match.start() for match in re.finditer(re.escape(value), text)]


def apply_spans(text: str, spans: Sequence[tuple[int, int, str]], new_by_kind: Mapping[str, str]) -> str:
    """Write each span's new value over PII-RADAR's text, left to right."""
    pieces, position = [], 0
    for start, end, kind in spans:
        if start < position:
            raise ValueError(f"overlapping swap positions at {start}")
        pieces += [text[position:start], new_by_kind[kind]]
        position = end
    return "".join([*pieces, text[position:]])
