"""The replacement controls: rewrites of the Long Stories (Short) stories that keep PII-RADAR's detections and change
only its values, so they replace exactly the spans PII-RADAR replaced and miss exactly the spans it missed.

A replaced span whose original equals one of the story's own profile values (full name, given name, last name, e-mail,
phone, card number, IP address) has a known type. Its PII-RADAR value is swapped, only where PII-RADAR wrote it in
place of that original (the text just before or after it matches), for:

- `faker`: a default Faker value of that type (first name of the sex of PII-RADAR's profile, any first name for other
  sexes; IPv6 for an IPv6 original, IPv4 otherwise);
- `mixed_profiles`: the value of that type, as written, from the profile PII-RADAR drew for another story, a different
  story per type, so the values no longer belong to one person; the name from a profile of the same sex;
- `consistent_profiles`: the same, but every type from the profile of one other story of the same sex;
- `faker_profiles`: every type from one Faker person made for the story (first name of the same sex). The e-mail is
  built from another Faker name (John Doe gets e.g. paul.smith@gmail.com), not Faker's example.com address, on
  gmail.com, yahoo.com or hotmail.com, or for 10% of e-mails on a company domain no other story uses;
- `faker_profiles_work_email`: the same with 90% company domains;
- `faker_profiles_random_work_email`: the same, but each company domain is 32 random lower-case letters, a dot and 3
  random letters (e.g. qwhdkeuwbfhaskdjhqwueybcnamzlpto.hra);
- `presidio_type_errors`: copies the type errors of Presidio (score threshold 0.7). Every typed span gets a label drawn
  from Presidio's label shares for its type over the spans Presidio found (`commands.scrubber_type_confusion`), and
  the value of that label's type: a donor profile value for the five profile types (a name span labeled as a person
  keeps its own part of the name), a Faker value for other labels (date, city, country, URL). If every name span of a
  story is labeled as a person, the donor values come from one donor of the same sex (as `consistent_profiles`),
  otherwise from a different donor per type (as `mixed_profiles`). The ledger keeps one replacement per original: the
  value of its first span.

Replaced spans without a known type (pronouns, places, parts of a value) keep PII-RADAR's value.
"""

from __future__ import annotations

import json
import random
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd
from faker import Faker

from .radar_controls import LEDGER, LOCALE, NAME_TYPES, TYPES, RadarStories, apply_spans, faker_value, occurrences
from .radar_controls import first_name_maker
from .type_confusion import MISSED
from .type_confusion import OUTPUT_DIR as CONFUSION_DIR

TAG_BY_VARIANT: Final = MappingProxyType(
    {
        "faker": "pii_radar_faker_values",
        "mixed_profiles": "pii_radar_mixed_profiles",
        "consistent_profiles": "pii_radar_consistent_profiles",
        "faker_profiles": "pii_radar_faker_profiles",
        "faker_profiles_work_email": "pii_radar_faker_profiles_work_email",
        "faker_profiles_random_work_email": "pii_radar_faker_profiles_random_work_email",
        "presidio_type_errors": "pii_radar_presidio_type_errors",
    }
)
# Type-error variants: the tool whose label shares are copied.
SCRUBBER_BY_TYPE_ERROR_VARIANT: Final = MappingProxyType({"presidio_type_errors": "presidio_t07"})
# Row of the confusion table each story profile field is counted under.
CONFUSION_TYPE_BY_KIND: Final = {
    "name": "NAME", "given_name": "NAME", "last_name": "NAME", "email": "EMAIL", "phone_number": "PHONE",
    "credit_card_number": "CREDIT_CARD", "ip_address": "IP",
}  # fmt: skip
# Tool label -> story profile field whose donor value fills the span.
PROFILE_KIND_BY_LABEL: Final = {
    "presidio_t07": {
        "PERSON": "name", "EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone_number",
        "CREDIT_CARD": "credit_card_number", "IP_ADDRESS": "ip_address",
    },
}  # fmt: skip
# Tool labels outside the profile, filled with a Faker value of the closest kind (Faker has no nationality, religion
# or politics list; a country is closest). Dates come from a fixed range: Faker's default range ends today, so the
# same seed would give other dates on another day.
DATE_RANGE: Final = (date(1950, 1, 1), date(2025, 12, 31))
FAKER_MAKER_BY_LABEL: Final = {
    "DATE_TIME": lambda fake: fake.date_between_dates(*DATE_RANGE).isoformat(),
    "LOCATION": lambda fake: fake.city(),
    "NRP": lambda fake: fake.country(),
    "URL": lambda fake: fake.url(),
}
UNTYPED: Final = "untyped"
NAME_PART_TYPES: Final = frozenset({*NAME_TYPES, "last_name"})
# A PII-RADAR value is swapped only where up to this many characters just before or just after it equal the text
# around its original, so the same value written elsewhere (a word of the story, the same number for two types) stays.
CONTEXT_CHARS: Final = 8
# Every typed span must be placed; more misses than this means the placement is not doing its job.
MAX_MISSING_SHARE: Final = 0.01
# The part of a Faker person's e-mail before the "@", built from a name; "#" is a random digit.
EMAIL_USER_PATTERNS: Final = (
    "{first}.{last}", "{last}.{first}", "{first}{last}", "{first}_{last}", "{initial}{last}", "{first}##",
    "{first}.{last}##",
)  # fmt: skip
# Faker-person variant -> (share of e-mails on a company domain, the rest on a free provider; letters of a random
# company domain name, or None for Faker's `domain_name()`). A company domain is never given to two stories.
EMAIL_STYLE_BY_VARIANT: Final = {
    "faker_profiles": (0.1, None),
    "faker_profiles_work_email": (0.9, None),
    "faker_profiles_random_work_email": (0.9, 32),
}
# Letters after the dot of a random company domain.
RANDOM_TLD_LETTERS: Final = 3
# Redraws of a company domain or of an e-mail name before giving up; Faker has far more of both than needed.
MAX_REDRAWS: Final = 1000


def email_part(name: str) -> str:
    """A name as it can stand in an e-mail address: lower case, accents dropped, letters and digits only."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_name.lower())


def work_domain(fake: Faker, letters: int | None, used_domains: set[str], domain_rng: random.Random) -> str:
    """A company domain not in `used_domains`, which it is then added to."""
    for _ in range(MAX_REDRAWS):
        if letters is None:
            domain = fake.domain_name()
        else:
            name = "".join(domain_rng.choices(string.ascii_lowercase, k=letters))
            domain = f"{name}.{''.join(domain_rng.choices(string.ascii_lowercase, k=RANDOM_TLD_LETTERS))}"
        if domain not in used_domains:
            used_domains.add(domain)
            return domain
    raise RuntimeError(f"no unused company domain in {MAX_REDRAWS} draws")


def faker_person(
    fake: Faker, sex: str, *, ipv6: bool, style: tuple, used_domains: set[str], domain_rng: random.Random
) -> dict[str, str]:
    """One Faker person over TYPES. Name, phone, card and IP belong together; the e-mail is built from another name,
    which shares neither part with theirs."""
    given_name, last_name = first_name_maker(fake, sex)(), fake.last_name()
    for _ in range(MAX_REDRAWS):
        first, last = email_part(fake.first_name()), email_part(fake.last_name())
        if first != email_part(given_name) and last != email_part(last_name):
            break
    else:
        raise RuntimeError(f"no name different from {given_name} {last_name} in {MAX_REDRAWS} draws")
    user = fake.random_element(EMAIL_USER_PATTERNS).format(first=first, last=last, initial=first[:1])
    work_share, letters = style
    is_work = fake.random.random() < work_share
    domain = work_domain(fake, letters, used_domains, domain_rng) if is_work else fake.free_email_domain()
    names = {"name": f"{given_name} {last_name}", "given_name": given_name, "last_name": last_name}
    # Faker draws in this order: the e-mail's digits, phone, card, IP.
    email, phone_number, card = f"{fake.numerify(user)}@{domain}", fake.phone_number(), fake.credit_card_number()
    ip_address = fake.ipv6() if ipv6 else fake.ipv4()
    return names | {"email": email, "phone_number": phone_number, "credit_card_number": card, "ip_address": ip_address}


def swap_positions(
    original_text: str, scrubbed: str, typed_pairs: Sequence[tuple[str, str, str]], all_originals: Iterable[str]
) -> tuple[list[tuple[int, int, str]], int]:
    """Where in PII-RADAR's text each typed value was written: (start, end, type) for every occurrence of a
    replacement whose surrounding text matches the surroundings of an occurrence of its original. Returns the spans
    and how many occurrences matched the originals of more than one type (left unswapped)."""
    # Where every original PII-RADAR replaced occurs in the story, longest first, without overlaps. The compared
    # context stops at the nearest of them, whose text PII-RADAR changed.
    values = sorted({o for o in all_originals if o}, key=len, reverse=True)
    regions = [m.span() for m in re.finditer("|".join(re.escape(v) for v in values), original_text)] if values else []

    def context_matches(start: int, end: int, at: int, length: int) -> bool:
        left_edge = max((e for s, e in regions if e <= start), default=0)
        right_edge = min((s for s, e in regions if s >= end), default=len(original_text))
        left = min(CONTEXT_CHARS, start - left_edge, at)
        right = min(CONTEXT_CHARS, right_edge - end, len(scrubbed) - at - length)
        before = left > 0 and scrubbed[at - left : at] == original_text[start - left : start]
        after = right > 0 and scrubbed[at + length : at + length + right] == original_text[end : end + right]
        return before or after

    spans, ambiguous = [], 0
    for replacement in dict.fromkeys(r for _, r, _ in typed_pairs):
        for at in occurrences(scrubbed, replacement):
            kinds = {
                kind
                for original, r, kind in typed_pairs
                if r == replacement
                for start in occurrences(original_text, original)
                if context_matches(start, start + len(original), at, len(replacement))
            }
            if len(kinds) == 1:
                spans.append((at, at + len(replacement), kinds.pop()))
            ambiguous += len(kinds) > 1
    return sorted(spans), ambiguous


def label_shares(scrubber: str, confusion_dir: Path) -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """Per confusion type, the tool's labels and their shares among the spans the tool found (missed left out)."""
    path = confusion_dir / scrubber / "confusion.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run src.datagen.commands.scrubber_type_confusion first")
    table = pd.read_csv(path, index_col=0)
    # The label columns come first and end just before the "missed" column.
    labels = tuple(table.columns[: table.columns.get_loc(MISSED)])
    if unknown := set(labels) - {*PROFILE_KIND_BY_LABEL[scrubber], *FAKER_MAKER_BY_LABEL}:
        raise ValueError(f"no replacement type for labels {sorted(unknown)} of {scrubber}")
    counts = table[list(labels)]
    shares = counts.div(counts.sum(axis=1), axis=0)
    return {row: (labels, shares.loc[row].to_numpy()) for row in table.index}


@dataclass
class ReplacementTally:
    """What one control run did, over all stories."""

    counts: Counter[str] = field(default_factory=Counter)  # PII-RADAR's ledger entries by type, UNTYPED included
    missing: int = 0  # typed values not placed in PII-RADAR's text
    ambiguous: int = 0  # occurrences matching the originals of several types
    swaps: int = 0  # values written
    # Type-error variants only: (confusion type, tool label) per placed span, and stories kept consistent.
    label_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    consistent_stories: int = 0

    @property
    def typed(self) -> int:
        return sum(count for kind, count in self.counts.items() if kind != UNTYPED)


def build_replacement_control(
    variant: str, stories: RadarStories, *, seed: int, confusion_dir: Path = CONFUSION_DIR
) -> tuple[list[dict], ReplacementTally]:
    """Every story of PII-RADAR's file rewritten by one variant, in file order, and what the run did. The random
    sources are shared across stories, so they must be visited in order: `rng` (donor and label draws), and `fake`
    and the domain RNG, reseeded per story."""
    rng, fake = np.random.default_rng(seed), Faker(LOCALE)
    used_domains: set[str] = set()
    scrubber = SCRUBBER_BY_TYPE_ERROR_VARIANT.get(variant)
    shares = label_shares(scrubber, confusion_dir) if scrubber else {}
    tally = ReplacementTally()

    def new_values(index: int, sex: str, pairs: list[dict], kinds: list[str]) -> dict[str, str]:
        typed = [kind for kind in dict.fromkeys(kinds) if kind != UNTYPED]
        if variant == "faker":
            fake.seed_instance(seed + index)
            known = [(pair, kind) for pair, kind in zip(pairs, kinds, strict=True) if kind != UNTYPED]
            return {kind: faker_value(fake, kind, pair["original"], sex) for pair, kind in known}
        if variant in EMAIL_STYLE_BY_VARIANT:
            fake.seed_instance(seed + index)
            ipv6 = any(":" in pair["original"] for pair, kind in zip(pairs, kinds, strict=True) if kind == "ip_address")
            style, domain_rng = EMAIL_STYLE_BY_VARIANT[variant], random.Random(seed + index)
            person = faker_person(fake, sex, ipv6=ipv6, style=style, used_domains=used_domains, domain_rng=domain_rng)
            return {kind: person[kind] for kind in typed}
        return stories.donor_values(rng, index, typed, sex, one_donor=variant != "mixed_profiles")

    def type_errors(index: int, sex: str, true_spans: list[tuple[int, int, str]]) -> tuple[list, dict, dict]:
        """Label the placed spans as the tool would; the spans keyed by their new value, the values, and the ledger."""
        kinds, labels = [kind for *_, kind in true_spans], []
        for kind in kinds:
            tool_labels, probabilities = shares[CONFUSION_TYPE_BY_KIND[kind]]
            labels.append(str(rng.choice(tool_labels, p=probabilities)))
        fake.seed_instance(seed + index)
        kind_by_label = PROFILE_KIND_BY_LABEL[scrubber]
        # A name span labeled as a person keeps its own name part; other spans take their label's profile field, or
        # the label itself (a Faker value). There is one donor when every name span is labeled as a person.
        targets = [kind_by_label.get(label, label) for label in labels]
        keys = [k if t == "name" and k in NAME_PART_TYPES else t for k, t in zip(kinds, targets, strict=True)]
        name_labels = [label for kind, label in zip(kinds, labels, strict=True) if kind in NAME_PART_TYPES]
        consistent = all(kind_by_label.get(label) == "name" for label in name_labels)
        unique_keys = list(dict.fromkeys(keys))
        values = stories.donor_values(rng, index, [k for k in unique_keys if k in TYPES], sex, one_donor=consistent)
        values |= {k: FAKER_MAKER_BY_LABEL[k](fake) for k in unique_keys if k in FAKER_MAKER_BY_LABEL}
        tally.label_counts.update(zip([CONFUSION_TYPE_BY_KIND[k] for k in kinds], labels, strict=True))
        tally.consistent_stories += consistent
        # The ledger keeps one replacement per original: the value written at its first span.
        ledger_by_kind: dict[str, str] = {}
        for kind, key in zip(kinds, keys, strict=True):
            ledger_by_kind.setdefault(kind, values[key])
        spans = [(start, end, key) for (start, end, _), key in zip(true_spans, keys, strict=True)]
        return spans, values, ledger_by_kind

    rows = []
    for index, record in enumerate(stories.records):
        pairs = json.loads(record[LEDGER])
        story_profile = stories.story_profiles[record["user_id"]]
        kinds = [next((k for k in TYPES if story_profile.get(k) == pair["original"]), UNTYPED) for pair in pairs]
        sex = stories.radar_profiles[index]["sex"]
        typed_pairs = [
            (pair["original"], pair["replacement"], kind)
            for pair, kind in zip(pairs, kinds, strict=True)
            if kind != UNTYPED and pair["replacement"]
        ]
        originals = (pair["original"] for pair in pairs)
        true_spans, ambiguous = swap_positions(record["text"], record["scrubbed_text"], typed_pairs, originals)
        if scrubber:
            spans, new_by_kind, ledger_by_kind = type_errors(index, sex, true_spans)
        else:
            spans, new_by_kind = true_spans, new_values(index, sex, pairs, kinds)
            ledger_by_kind = new_by_kind
        placed = {kind for *_, kind in true_spans}
        tally.missing += sum(1 for _, _, kind in typed_pairs if kind not in placed)
        tally.ambiguous += ambiguous
        tally.swaps += len(spans)
        tally.counts.update(kinds)
        ledger = [
            {"original": pair["original"], "replacement": ledger_by_kind.get(kind, pair["replacement"])}
            for pair, kind in zip(pairs, kinds, strict=True)
        ]
        scrubbed = apply_spans(record["scrubbed_text"], spans, new_by_kind)
        extra = {"scrubbed_text": scrubbed, LEDGER: json.dumps(ledger), "replacement_types": json.dumps(kinds)}
        rows.append(record | extra)
    return rows, tally
