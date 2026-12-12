"""The replacement controls: rewrites of the Long Stories (Short) stories that keep PII-RADAR's detections and change
only its values.

Both start from PII-RADAR's output on the stories (pii_masker's `nemotron_english.regen_new_better.jsonl`), so they
replace exactly the spans PII-RADAR replaced and miss exactly the spans it missed. Each replaced span whose original text equals one
of the story's own profile values (full name, given name, last name, e-mail, phone, card number, IP address) has a
known type; its PII-RADAR value is swapped, only where PII-RADAR wrote it in place of that original (the text just
before or after it matches), for:

- `faker`: a default Faker value of that type (first name of the same sex as PII-RADAR's profile, any first name for other sexes; IPv6 for an IPv6
  original, IPv4 otherwise);
- `mixed_profiles`: the value of that type, exactly as written, from the profile PII-RADAR drew for another story.
  Every type takes a different story's profile, so name, e-mail, phone, card and IP no longer belong to one person.
  The name comes from a profile of the same sex as the story's own PII-RADAR profile.
- `consistent_profiles`: the same values, but every type comes from one single profile: the profile PII-RADAR drew
  for one other story of the same sex. So name, e-mail, phone, card and IP still belong to one person.
- `faker_profiles`: every type comes from one Faker person made for the story (first name of the same sex as
  PII-RADAR's profile). Its e-mail is realistic but does not match the person: it is built from another Faker name
  (John Doe gets e.g. paul.smith@gmail.com) on a real-looking domain (gmail.com, yahoo.com, hotmail.com, or a company
  domain), not Faker's default example.com address.
  10% of e-mails use a company domain that no other story uses, the rest a free provider.
- `faker_profiles_work_email`: the same, but 90% of e-mails use a company domain that no other story uses, and only
  the rest use gmail.com, yahoo.com or hotmail.com.
- `faker_profiles_random_work_email`: the same as `faker_profiles_work_email`, but each company domain is 32 random
  lower-case letters, a dot and 3 random letters (e.g. qwhdkeuwbfhaskdjhqwueybcnamzlpto.hra).
- `presidio_type_errors`: copies the type errors Presidio (score threshold 0.7) makes. Every typed span gets a label
  drawn from Presidio's label shares for that type, counted over the spans Presidio found (written by
  `src.edit_regen.datagen.commands.scrubber_type_confusion`). A span gets the value of its label's type: a donor profile value for the five
  profile types, a Faker value for other labels (date, city, country, URL). A name span labeled as a person keeps
  its own part of the name (given name, last name or full name). If every name span of a story is labeled as a
  person, all profile values come from one donor of the same sex (as `consistent_profiles`); otherwise each type
  comes from a different donor (as `mixed_profiles`). The ledger keeps one replacement per original: the value of its
  first span.

Replaced spans without a known type (pronouns, places, parts of a value) keep PII-RADAR's value.
"""

from __future__ import annotations

import json
import random
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd
from faker import Faker

from .radar_controls import (
    LEDGER,
    LOCALE,
    NAME_TYPES,
    TYPES,
    RadarStories,
    apply_spans,
    donor_values,
    faker_value,
    occurrences,
    one_donor_values,
)
from .type_confusion import MISSED
from .type_confusion import OUTPUT_DIR as CONFUSION_DIR

TAG_BY_VARIANT: Final = MappingProxyType(
    {
        "faker": "regen_new_better_faker_values",
        "mixed_profiles": "regen_new_better_mixed_profiles",
        "consistent_profiles": "regen_new_better_consistent_profiles",
        "faker_profiles": "regen_new_better_faker_profiles",
        "faker_profiles_work_email": "regen_new_better_faker_profiles_work_email",
        "faker_profiles_random_work_email": "regen_new_better_faker_profiles_random_work_email",
        "presidio_type_errors": "regen_new_better_presidio_type_errors",
    }
)
# Type-error variants: the tool whose label shares are copied.
SCRUBBER_BY_TYPE_ERROR_VARIANT: Final = MappingProxyType({"presidio_type_errors": "presidio_t07"})
# Row of the confusion table each story profile field is counted under.
CONFUSION_TYPE_BY_KIND: Final = MappingProxyType(
    {
        "name": "NAME",
        "given_name": "NAME",
        "last_name": "NAME",
        "email": "EMAIL",
        "phone_number": "PHONE",
        "credit_card_number": "CREDIT_CARD",
        "ip_address": "IP",
    }
)
# Tool label -> story profile field whose donor value fills the span.
PROFILE_KIND_BY_LABEL: Final = MappingProxyType(
    {
        "presidio_t07": MappingProxyType(
            {
                "PERSON": "name",
                "EMAIL_ADDRESS": "email",
                "PHONE_NUMBER": "phone_number",
                "CREDIT_CARD": "credit_card_number",
                "IP_ADDRESS": "ip_address",
            }
        ),
    }
)
# Tool labels outside the profile, filled with a Faker value of the closest kind. Faker has no nationality,
# religion or politics list; a country is the closest. Dates come from a fixed range: Faker's default range ends
# today, so the same seed would give other dates on another day.
DATE_RANGE: Final = (date(1950, 1, 1), date(2025, 12, 31))
FAKER_MAKER_BY_LABEL: Final = MappingProxyType(
    {
        "DATE_TIME": lambda fake: fake.date_between_dates(*DATE_RANGE).isoformat(),
        "LOCATION": lambda fake: fake.city(),
        "NRP": lambda fake: fake.country(),
        "URL": lambda fake: fake.url(),
    }
)
TYPES_COLUMN: Final = "replacement_types"
UNTYPED: Final = "untyped"
NAME_PART_TYPES: Final = frozenset({*NAME_TYPES, "last_name"})
# A PII-RADAR value is swapped only where up to this many characters just before or just after it equal the text
# around its original, so the same value written elsewhere (a word of the story, or the same number for two types) stays.
CONTEXT_CHARS: Final = 8
# Every typed span must be placed; more misses than this means the placement is not doing its job.
MAX_MISSING_SHARE: Final = 0.01
# The part of a Faker person's e-mail before the "@", built from their own name; "#" is a random digit.
EMAIL_USER_PATTERNS: Final = (
    "{first}.{last}",
    "{last}.{first}",
    "{first}{last}",
    "{first}_{last}",
    "{initial}{last}",
    "{first}##",
    "{first}.{last}##",
)


@dataclass(frozen=True)
class EmailStyle:
    """How a Faker person's e-mail domain is chosen.

    Attributes:
        work_share: share of e-mails on a company domain (Faker's `domain_name()`); the rest use a free provider.
        unique_work_domains: whether a company domain already given to another story is drawn again.
        random_domain_letters: if set, a company domain is this many random letters, a dot and
            RANDOM_TLD_LETTERS random letters, instead of Faker's `domain_name()`.
    """

    work_share: float
    unique_work_domains: bool
    random_domain_letters: int | None


EMAIL_STYLE_BY_VARIANT: Final = MappingProxyType(
    {
        "faker_profiles": EmailStyle(work_share=0.1, unique_work_domains=True, random_domain_letters=None),
        "faker_profiles_work_email": EmailStyle(work_share=0.9, unique_work_domains=True, random_domain_letters=None),
        "faker_profiles_random_work_email": EmailStyle(
            work_share=0.9, unique_work_domains=True, random_domain_letters=32
        ),
    }
)
# Letters after the dot of a random company domain.
RANDOM_TLD_LETTERS: Final = 3
# Redraws of a company domain or of an e-mail name before giving up; Faker has far more of both than needed.
MAX_REDRAWS: Final = 1000


def known_type(original: str, story_profile: Mapping[str, str]) -> str:
    """The story profile field whose value the detected text is, or UNTYPED."""
    return next((kind for kind in TYPES if story_profile.get(kind) == original), UNTYPED)


def email_part(name: str) -> str:
    """A name as it can stand in an e-mail address: lower case, accents dropped, letters and digits only."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_name.lower())


def random_letters(rng: random.Random, count: int) -> str:
    return "".join(rng.choices(string.ascii_lowercase, k=count))


def work_domain(fake: Faker, style: EmailStyle, used_domains: set[str], domain_rng: random.Random) -> str:
    """A company domain; with `style.unique_work_domains`, one not in `used_domains`, which it is then added to."""

    def draw() -> str:
        if style.random_domain_letters is None:
            return fake.domain_name()
        name = random_letters(domain_rng, style.random_domain_letters)
        return f"{name}.{random_letters(domain_rng, RANDOM_TLD_LETTERS)}"

    if not style.unique_work_domains:
        return draw()
    domain = next((d for d in (draw() for _ in range(MAX_REDRAWS)) if d not in used_domains), None)
    if domain is None:
        raise RuntimeError(f"no unused company domain in {MAX_REDRAWS} draws")
    used_domains.add(domain)
    return domain


def name_email(
    fake: Faker,
    given_name: str,
    last_name: str,
    *,
    style: EmailStyle,
    used_domains: set[str],
    domain_rng: random.Random,
) -> str:
    """A realistic e-mail with this name in the user part, on a free or company domain."""
    first, last = email_part(given_name), email_part(last_name)
    pattern = fake.random_element(EMAIL_USER_PATTERNS).format(first=first, last=last, initial=first[:1])
    is_work = fake.random.random() < style.work_share
    domain = work_domain(fake, style, used_domains, domain_rng) if is_work else fake.free_email_domain()
    return f"{fake.numerify(pattern)}@{domain}"


def other_name(fake: Faker, *, given_name: str, last_name: str) -> tuple[str, str]:
    """A Faker first and last name that share neither part with the given person's name."""
    pairs = ((fake.first_name(), fake.last_name()) for _ in range(MAX_REDRAWS))
    differs = ((first, last) for first, last in pairs if email_part(first) != email_part(given_name))
    pair = next(((first, last) for first, last in differs if email_part(last) != email_part(last_name)), None)
    if pair is None:
        raise RuntimeError(f"no name different from {given_name} {last_name} in {MAX_REDRAWS} draws")
    return pair


def faker_person(
    fake: Faker, sex: str, *, ipv6: bool, style: EmailStyle, used_domains: set[str], domain_rng: random.Random
) -> dict[str, str]:
    """One Faker person over TYPES. Name, phone, card and IP belong together; the e-mail is built from another name."""
    first = {"male": fake.first_name_male, "female": fake.first_name_female}.get(sex, fake.first_name)
    given_name, last_name = first(), fake.last_name()
    email_given, email_last = other_name(fake, given_name=given_name, last_name=last_name)
    return {
        "name": f"{given_name} {last_name}",
        "given_name": given_name,
        "last_name": last_name,
        "email": name_email(
            fake, email_given, email_last, style=style, used_domains=used_domains, domain_rng=domain_rng
        ),
        "phone_number": fake.phone_number(),
        "credit_card_number": fake.credit_card_number(),
        "ip_address": fake.ipv6() if ipv6 else fake.ipv4(),
    }


def replaced_regions(text: str, originals: Iterable[str]) -> list[tuple[int, int]]:
    """Where every original PII-RADAR replaced occurs in the story, longest first, without overlaps."""
    values = sorted({o for o in originals if o}, key=len, reverse=True)
    if not values:
        return []
    return [match.span() for match in re.finditer("|".join(re.escape(v) for v in values), text)]


def context_matches(
    original_text: str,
    scrubbed: str,
    regions: Sequence[tuple[int, int]],
    *,
    start: int,
    end: int,
    at: int,
    length: int,
) -> bool:
    """Whether the text just before or just after scrubbed[at:at+length] equals the text around original[start:end].
    The compared text stops at the nearest other replaced span, whose text PII-RADAR changed."""
    left_edge = max((e for s, e in regions if e <= start), default=0)
    right_edge = min((s for s, e in regions if s >= end), default=len(original_text))
    left = min(CONTEXT_CHARS, start - left_edge, at)
    right = min(CONTEXT_CHARS, right_edge - end, len(scrubbed) - at - length)
    before = left > 0 and scrubbed[at - left : at] == original_text[start - left : start]
    after = right > 0 and scrubbed[at + length : at + length + right] == original_text[end : end + right]
    return before or after


def swap_positions(
    original_text: str,
    scrubbed: str,
    typed_pairs: Sequence[tuple[str, str, str]],
    all_originals: Iterable[str],
) -> tuple[list[tuple[int, int, str]], int]:
    """Where in PII-RADAR's text each typed value was written: (start, end, type) for every occurrence of a
    replacement whose surrounding text matches the surroundings of an occurrence of its original. Returns the spans
    and how many occurrences matched the originals of more than one type (left unswapped)."""
    regions = replaced_regions(original_text, all_originals)
    spans, ambiguous = [], 0
    for replacement in dict.fromkeys(r for _, r, _ in typed_pairs):
        for at in occurrences(scrubbed, replacement):
            kinds = {
                kind
                for original, r, kind in typed_pairs
                if r == replacement
                for start in occurrences(original_text, original)
                if context_matches(
                    original_text,
                    scrubbed,
                    regions,
                    start=start,
                    end=start + len(original),
                    at=at,
                    length=len(replacement),
                )
            }
            if len(kinds) == 1:
                spans.append((at, at + len(replacement), kinds.pop()))
            ambiguous += len(kinds) > 1
    return sorted(spans), ambiguous


def label_shares(
    scrubber: str, confusion_dir: Path = CONFUSION_DIR
) -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """Per confusion type, the tool's labels and their shares among the spans the tool found (missed left out)."""
    path = confusion_dir / scrubber / "confusion.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run src.edit_regen.datagen.commands.scrubber_type_confusion --scrubber {scrubber} first")
    table = pd.read_csv(path, index_col=0)
    # The label columns come first and end just before the "missed" column.
    labels = tuple(table.columns[: table.columns.get_loc(MISSED)])
    known = {*PROFILE_KIND_BY_LABEL[scrubber], *FAKER_MAKER_BY_LABEL}
    if unknown := set(labels) - known:
        raise ValueError(f"no replacement type for labels {sorted(unknown)} of {scrubber}")
    counts = table[list(labels)]
    shares = counts.div(counts.sum(axis=1), axis=0)
    return {row: (labels, shares.loc[row].to_numpy()) for row in table.index}


def draw_labels(
    spans: Sequence[tuple[int, int, str]],
    shares: Mapping[str, tuple[Sequence[str], np.ndarray]],
    rng: np.random.Generator,
) -> list[str]:
    """One tool label per span, drawn from the label shares of the span's type."""
    drawn = []
    for _, _, kind in spans:
        labels, probabilities = shares[CONFUSION_TYPE_BY_KIND[kind]]
        drawn.append(str(rng.choice(labels, p=probabilities)))
    return drawn


def labeled_kind(kind: str, label: str, profile_kind_by_label: Mapping[str, str]) -> str:
    """The value key a span of `kind` labeled `label` is filled with: its own name part if a name span is labeled
    as a person, the label's profile field for another profile label, else the label itself (a Faker value)."""
    target = profile_kind_by_label.get(label, label)
    return kind if target == "name" and kind in NAME_PART_TYPES else target


def type_error_values(
    true_spans: Sequence[tuple[int, int, str]],
    labels: Sequence[str],
    *,
    profile_kind_by_label: Mapping[str, str],
    draw_donor: Callable[[Sequence[str], bool], dict[str, str]],
    fake: Faker,
) -> tuple[list[tuple[int, int, str]], dict[str, str], bool]:
    """Spans keyed by the value each one gets, the values, and whether the story's profile is consistent.

    `draw_donor(kinds, consistent)` returns donor values for those profile fields, from one donor if `consistent`.
    The profile is consistent when every name span is labeled as a person.
    """
    spans = [
        (start, end, labeled_kind(kind, label, profile_kind_by_label))
        for (start, end, kind), label in zip(true_spans, labels, strict=True)
    ]
    consistent = all(
        profile_kind_by_label.get(label) == "name"
        for (*_, kind), label in zip(true_spans, labels, strict=True)
        if kind in NAME_PART_TYPES
    )
    keys = list(dict.fromkeys(key for *_, key in spans))
    values = draw_donor([k for k in keys if k in TYPES], consistent) | {
        k: FAKER_MAKER_BY_LABEL[k](fake) for k in keys if k in FAKER_MAKER_BY_LABEL
    }
    return spans, values, consistent


@dataclass
class ReplacementTally:
    """What one control run did, over all stories."""

    # Replaced spans of PII-RADAR's ledger by type (UNTYPED included).
    counts: Counter[str] = field(default_factory=Counter)
    # Typed values not found in PII-RADAR's text, occurrences matching several types, and values written.
    missing: int = 0
    ambiguous: int = 0
    swaps: int = 0
    # Type-error variants only: (confusion type, tool label) per placed span, and stories kept consistent.
    label_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    consistent_stories: int = 0

    @property
    def typed(self) -> int:
        return sum(count for kind, count in self.counts.items() if kind != UNTYPED)


class _ReplacementRun:
    """One variant over the stories, in file order. The random sources are shared across stories, so the stories
    must be visited in order: `rng` (donor and label draws), and `fake` / the domain RNG reseeded per story."""

    def __init__(self, variant: str, stories: RadarStories, *, seed: int, confusion_dir: Path) -> None:
        self.variant = variant
        self.stories = stories
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.fake = Faker(LOCALE)
        # Company domains handed out so far, so a unique-domain variant never gives two stories the same one.
        self.used_domains: set[str] = set()
        self.scrubber = SCRUBBER_BY_TYPE_ERROR_VARIANT.get(variant)
        # Type-error variants only: the tool's label shares.
        self.shares = label_shares(self.scrubber, confusion_dir) if self.scrubber else {}
        self.tally = ReplacementTally()

    def story(self, index: int, record: Mapping[str, object]) -> dict:
        """The record with its typed values swapped in `scrubbed_text`, and the ledger and types to match."""
        pairs = json.loads(record[LEDGER])
        kinds = [known_type(pair["original"], self.stories.story_profiles[record["user_id"]]) for pair in pairs]
        typed = [kind for kind in dict.fromkeys(kinds) if kind != UNTYPED]
        new_by_kind = self._new_values(index, pairs, kinds, typed)
        typed_pairs = [
            (pair["original"], pair["replacement"], kind)
            for pair, kind in zip(pairs, kinds, strict=True)
            if kind != UNTYPED and pair["replacement"]
        ]
        true_spans, ambiguous = swap_positions(
            record["text"], record["scrubbed_text"], typed_pairs, (pair["original"] for pair in pairs)
        )
        if self.scrubber:
            spans, new_by_kind, ledger_by_kind = self._type_errors(index, true_spans)
        else:
            spans, ledger_by_kind = true_spans, new_by_kind
        scrubbed = apply_spans(record["scrubbed_text"], spans, new_by_kind)
        placed = Counter(kind for *_, kind in true_spans)
        self.tally.missing += sum(1 for _, _, kind in typed_pairs if not placed[kind])
        self.tally.ambiguous += ambiguous
        self.tally.swaps += len(spans)
        self.tally.counts.update(kinds)
        ledger = [
            {"original": pair["original"], "replacement": ledger_by_kind.get(kind, pair["replacement"])}
            for pair, kind in zip(pairs, kinds, strict=True)
        ]
        return record | {"scrubbed_text": scrubbed, LEDGER: json.dumps(ledger), TYPES_COLUMN: json.dumps(kinds)}

    def _new_values(
        self, index: int, pairs: Sequence[Mapping[str, str]], kinds: Sequence[str], typed: Sequence[str]
    ) -> dict[str, str]:
        """The value each type is swapped for; empty for a type-error variant, whose values follow the labels."""
        sex = self.stories.radar_profiles[index]["sex"]
        if self.variant == "faker":
            self.fake.seed_instance(self.seed + index)
            return {
                kind: faker_value(self.fake, kind, pair["original"], sex)
                for pair, kind in zip(pairs, kinds, strict=True)
                if kind != UNTYPED
            }
        if self.scrubber:
            return {}
        if self.variant in EMAIL_STYLE_BY_VARIANT:
            self.fake.seed_instance(self.seed + index)
            ipv6 = any(":" in pair["original"] for pair, kind in zip(pairs, kinds, strict=True) if kind == "ip_address")
            person = faker_person(
                self.fake,
                sex,
                ipv6=ipv6,
                style=EMAIL_STYLE_BY_VARIANT[self.variant],
                used_domains=self.used_domains,
                domain_rng=random.Random(self.seed + index),
            )
            return {kind: person[kind] for kind in typed}
        draw = donor_values if self.variant == "mixed_profiles" else one_donor_values
        return draw(
            self.stories.radar_profiles, self.stories.index_by_sex, self.rng, index=index, kinds=typed, sex=sex
        )

    def _type_errors(
        self, index: int, true_spans: Sequence[tuple[int, int, str]]
    ) -> tuple[list[tuple[int, int, str]], dict[str, str], dict[str, str]]:
        """Label the placed spans as the tool would; the spans keyed by their new value, the values, and the ledger."""
        labels = draw_labels(true_spans, self.shares, self.rng)
        self.fake.seed_instance(self.seed + index)
        sex = self.stories.radar_profiles[index]["sex"]
        spans, new_by_kind, consistent = type_error_values(
            true_spans,
            labels,
            profile_kind_by_label=PROFILE_KIND_BY_LABEL[self.scrubber],
            draw_donor=lambda kinds, one: (one_donor_values if one else donor_values)(
                self.stories.radar_profiles, self.stories.index_by_sex, self.rng, index=index, kinds=kinds, sex=sex
            ),
            fake=self.fake,
        )
        self.tally.label_counts.update(
            (CONFUSION_TYPE_BY_KIND[kind], label) for (*_, kind), label in zip(true_spans, labels, strict=True)
        )
        self.tally.consistent_stories += consistent
        # The ledger keeps one replacement per original: the value written at its first span.
        ledger_by_kind: dict[str, str] = {}
        for (*_, key), (*_, kind) in zip(spans, true_spans, strict=True):
            ledger_by_kind.setdefault(kind, new_by_kind[key])
        return spans, new_by_kind, ledger_by_kind


def build_replacement_control(
    variant: str, stories: RadarStories, *, seed: int, confusion_dir: Path = CONFUSION_DIR
) -> tuple[list[dict], ReplacementTally]:
    """Every story of PII-RADAR's file rewritten by one variant, in file order, and what the run did."""
    run = _ReplacementRun(variant, stories, seed=seed, confusion_dir=confusion_dir)
    rows = [run.story(index, record) for index, record in enumerate(stories.records)]
    return rows, run.tally
