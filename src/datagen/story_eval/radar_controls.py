"""What the control rewrites of the Long Stories (Short) stories share: PII-RADAR's output they start from, and the
values they write in place of its own.

PII-RADAR rewrote every story, replacing the PII it detected with values of a profile it drew per story; its file
(`nemotron_english.pii_radar.jsonl`) carries that profile (`radar_profiles`) and an `original -> replacement` ledger
(`radar_replacements`) per story. The controls swap the values, keep the detections, and are written next to it under
the corpus's own name (`long_stories_english.<tag>.jsonl`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from faker import Faker

from ..common.jsonl import read_jsonl
from ..common.paths import PROFILES_DIR, SCRUBBED_DIR

STORIES_DIR: Final = SCRUBBED_DIR / "external"
# The source files of the corpus keep its old stem; the control files are named after the corpus.
SOURCE_STEM: Final = "nemotron_english"
# The contact profiles the stories were filled from (built from nvidia/Nemotron-PII).
STORY_PROFILES: Final = PROFILES_DIR / "nemotron_english.jsonl"
LEDGER: Final = "radar_replacements"
LOCALE: Final = "en_US"
# Story profile fields, which PII-RADAR's profiles hold too ("name" is given and last name joined).
TYPES: Final = ("name", "given_name", "last_name", "email", "phone_number", "credit_card_number", "ip_address")
NAME_TYPES: Final = frozenset({"name", "given_name"})


def radar_file(stories_dir: Path = STORIES_DIR) -> Path:
    return stories_dir / f"{SOURCE_STEM}.pii_radar.jsonl"


def control_file(out_dir: Path, tag: str) -> Path:
    return out_dir / f"long_stories_english.{tag}.jsonl"


def profile_value(profile: Mapping[str, str], kind: str) -> str:
    return f"{profile['given_name']} {profile['last_name']}" if kind == "name" else profile[kind]


@dataclass(frozen=True)
class RadarStories:
    """PII-RADAR's records in file order, the story profiles by id, the profiles PII-RADAR drew (parallel to the
    records), and the story indices per sex of those: the pools donors come from."""

    records: list[dict]
    story_profiles: dict[str, dict]
    radar_profiles: list[dict[str, str]]
    index_by_sex: dict[str, np.ndarray]

    def donor_values(
        self, rng: np.random.Generator, index: int, kinds: Sequence[str], sex: str, *, one_donor: bool
    ) -> dict[str, str]:
        """One value per type from PII-RADAR's profile of another story: all from one donor of `sex` if `one_donor`,
        else each from a distinct donor (names from donors of `sex`)."""
        if one_donor:
            pool = self.index_by_sex[sex][self.index_by_sex[sex] != index]
            if not len(pool):
                raise ValueError(f"story {index} is the only one with sex {sex!r}; no other profile to draw from")
            donor = self.radar_profiles[int(rng.choice(pool))]
            return {kind: profile_value(donor, kind) for kind in kinds}
        used, chosen = {index}, {}
        for kind in kinds:
            pool = self.index_by_sex[sex] if kind in NAME_TYPES else np.arange(len(self.radar_profiles))
            # More distinct candidates than stories already used, so one of them is always new.
            candidates = rng.choice(pool, size=len(TYPES) + 1, replace=False)
            donor = next(int(d) for d in candidates if d not in used)
            used.add(donor)
            chosen[kind] = profile_value(self.radar_profiles[donor], kind)
        return chosen


def load_radar_stories(stories_dir: Path, story_profiles_path: Path) -> RadarStories:
    records = list(read_jsonl(radar_file(stories_dir)))
    story_profiles = {p["profile_id"]: p for p in read_jsonl(story_profiles_path)}
    # PII-RADAR's profile is a `key:value; key:value` string.
    raw_profiles = [json.loads(r["radar_profiles"])[0] for r in records]
    radar_profiles = [dict(part.split(":", 1) for part in raw.split("; ")) for raw in raw_profiles]
    sexes = {p["sex"] for p in radar_profiles}
    index_by_sex = {sex: np.flatnonzero([p["sex"] == sex for p in radar_profiles]) for sex in sexes}
    return RadarStories(records, story_profiles, radar_profiles, index_by_sex)


def first_name_maker(fake: Faker, sex: str) -> Callable[[], str]:
    # PII-RADAR profiles also list other sexes (non-binary, agender, ...); Faker has no first names for them.
    return {"male": fake.first_name_male, "female": fake.first_name_female}.get(sex, fake.first_name)


def faker_value(fake: Faker, kind: str, original: str, sex: str) -> str:
    first = first_name_maker(fake, sex)
    if kind == "name":
        return f"{first()} {fake.last_name()}"
    makers = {
        "given_name": first,
        "last_name": fake.last_name,
        "email": fake.email,
        "phone_number": fake.phone_number,
        "credit_card_number": fake.credit_card_number,
        "ip_address": fake.ipv6 if ":" in original else fake.ipv4,
    }
    return makers[kind]()


def occurrences(text: str, value: str) -> list[int]:
    """Start of every non-overlapping occurrence of `value` in `text`."""
    return [match.start() for match in re.finditer(re.escape(value), text)]


def apply_spans(text: str, spans: Sequence[tuple[int, int, str]], new_by_kind: Mapping[str, str]) -> str:
    """Write each span's new value over the text, left to right."""
    pieces, position = [], 0
    for start, end, kind in spans:
        if start < position:
            raise ValueError(f"overlapping swap positions at {start}")
        pieces += [text[position:start], new_by_kind[kind]]
        position = end
    return "".join([*pieces, text[position:]])
