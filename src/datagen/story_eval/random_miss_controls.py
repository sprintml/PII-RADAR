"""Two rewrites of the original Long Stories (Short) stories that replace the known PII at random, missing as often as
PII-RADAR does over all PII types together.

Every story holds each of its 5 profile values (full name, e-mail, phone, card number, IP address) exactly once, where
the template has [NAME], [EMAIL], [PHONE], [CREDIT_CARD] and [IP]. We count the values PII-RADAR left whole in its
output, then leave exactly that many values, chosen at random among all stories and types, and replace every other by:

- `faker`: a default Faker value of that type (first name of the story's sex; IPv6 for an IPv6 original);
- `mixed_profiles`: the value of that type from the profile PII-RADAR drew for another story, a different story per
  type; the name comes from a profile of the story's sex.

Nothing else changes (pronouns stay as written).
"""

from __future__ import annotations

import json
from collections import Counter
from types import MappingProxyType
from typing import Final

import numpy as np
from faker import Faker

from .radar_controls import LEDGER, LOCALE, RadarStories, apply_spans, faker_value, occurrences

TAG_BY_VARIANT: Final = MappingProxyType(
    {"faker": "radar_miss_rate_faker_values", "mixed_profiles": "radar_miss_rate_mixed_profiles"}
)
# The PII types each story template holds exactly once.
TYPES: Final = ("name", "email", "phone_number", "credit_card_number", "ip_address")


def build_random_miss_control(
    variant: str, stories: RadarStories, *, seed: int
) -> tuple[list[dict], dict[str, int], Counter[str]]:
    """The rewritten stories in file order, the whole values PII-RADAR left by type, and those this rewrite left."""
    radar = stories.records
    profiles = [stories.story_profiles[r["user_id"]] for r in radar]
    rng = np.random.default_rng(seed)
    missed_by_radar = {t: sum(p[t] in r["scrubbed_text"] for r, p in zip(radar, profiles)) for t in TYPES}
    slots = [(index, t) for index in range(len(radar)) for t in TYPES]
    picked = rng.choice(len(slots), size=sum(missed_by_radar.values()), replace=False)
    missed = {slots[int(i)] for i in picked}
    fake = Faker(LOCALE)
    rows, left = [], Counter()
    for index, (record, profile) in enumerate(zip(radar, profiles, strict=True)):
        text = record["text"]
        replaced = [t for t in TYPES if (index, t) not in missed]
        if variant == "faker":
            fake.seed_instance(seed + index)
            new_by_kind = {t: faker_value(fake, t, profile[t], profile["sex"]) for t in replaced}
        else:
            new_by_kind = stories.donor_values(rng, index, replaced, profile["sex"], one_donor=False)
        spans = []
        for t in replaced:
            found = occurrences(text, profile[t])
            if len(found) != 1:
                raise ValueError(f"{record['user_id']}: {t} occurs {len(found)} times, expected once")
            spans.append((found[0], found[0] + len(profile[t]), t))
        scrubbed = apply_spans(text, sorted(spans), new_by_kind)
        left.update(t for t in TYPES if profile[t] in scrubbed)
        ledger = json.dumps([{"original": profile[t], "replacement": new_by_kind[t]} for t in replaced])
        row = {"user_id": record["user_id"], "template": record["template"], "text": text, "scrubbed_text": scrubbed}
        rows.append(row | {LEDGER: ledger, "missed_types": json.dumps([t for t in TYPES if t not in replaced])})
    return rows, missed_by_radar, left
