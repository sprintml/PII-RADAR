"""Two control rewrites of the Long Stories (Short) stories that keep PII-RADAR's detections and change only its values.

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

Replaced spans without a known type (pronouns, places, parts of a value) keep PII-RADAR's value. Writes
`data/scrubbed/external/long_stories_english.<tag>.jsonl` with the same columns as PII-RADAR's file.

    .venv/bin/python -m src.edit_regen.datagen.commands.build_story_replacement_controls --variant faker
"""

from __future__ import annotations

import json
import random
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

import numpy as np
import pandas as pd
import typer
from faker import Faker

from src.edit_regen.datagen.commands.scrubber_type_confusion import MISSED
from src.edit_regen.datagen.commands.scrubber_type_confusion import OUTPUT_DIR as CONFUSION_DIR
from src.edit_regen.datagen.common.jsonl import read_jsonl, write_jsonl
from src.edit_regen.datagen.common.paths import PROFILES_DIR, SCRUBBED_DIR

SOURCE_TAG: Final = "regen_new_better"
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
TYPES_COLUMN: Final = "replacement_types"
# Story profile field -> PII-RADAR profile field holding the same type. "name" is given and last name joined.
TYPES: Final = ("name", "given_name", "last_name", "email", "phone_number", "credit_card_number", "ip_address")
UNTYPED: Final = "untyped"
NAME_TYPES: Final = frozenset({"name", "given_name"})
NAME_PART_TYPES: Final = frozenset({*NAME_TYPES, "last_name"})
LOCALE: Final = "en_US"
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

app = typer.Typer(add_completion=False)


def parse_profile(raw: str) -> dict[str, str]:
    """PII-RADAR's `key:value; key:value` profile string as a dict."""
    return dict(part.split(":", 1) for part in raw.split("; "))


def known_type(original: str, story_profile: Mapping[str, str]) -> str:
    """The story profile field whose value the detected text is, or UNTYPED."""
    return next((field for field in TYPES if story_profile.get(field) == original), UNTYPED)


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


def apply_spans(text: str, spans: Sequence[tuple[int, int, str]], new_by_kind: Mapping[str, str]) -> str:
    """Write each span's new value over PII-RADAR's text, left to right."""
    pieces, position = [], 0
    for start, end, kind in spans:
        if start < position:
            raise ValueError(f"overlapping swap positions at {start}")
        pieces += [text[position:start], new_by_kind[kind]]
        position = end
    return "".join([*pieces, text[position:]])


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


@app.command()
def main(
    variant: Annotated[str, typer.Option(help=f"One of {sorted(TAG_BY_VARIANT)}.")],
    seed: Annotated[int, typer.Option(help="Seed for Faker and for the donor draws.")] = 20261106,
    stories_dir: Annotated[Path, typer.Option(help="Where PII-RADAR's story file is read.")] = STORIES_DIR,
    out_dir: Annotated[Path, typer.Option(help="Where the control file is written.")] = STORIES_DIR,
    story_profiles_path: Annotated[
        Path, typer.Option("--story-profiles", help="The contact profiles the stories were filled from.")
    ] = STORY_PROFILES,
    confusion_dir: Annotated[
        Path,
        typer.Option(help="Root of `scrubber_type_confusion` outputs (type-error variants read and write it)."),
    ] = CONFUSION_DIR,
) -> None:
    """Write one control rewrite of the stories."""
    if variant not in TAG_BY_VARIANT:
        raise typer.BadParameter(f"variant must be one of {sorted(TAG_BY_VARIANT)}")
    source = stories_dir / f"{SOURCE_STEM}.{SOURCE_TAG}.jsonl"
    output = out_dir / f"{STEM}.{TAG_BY_VARIANT[variant]}.jsonl"
    if output.exists():
        raise typer.BadParameter(f"{output} exists; delete it first to rebuild")
    records = list(read_jsonl(source))
    story_profiles = {p["profile_id"]: p for p in read_jsonl(story_profiles_path)}
    radar_profiles = [parse_profile(json.loads(r[PROFILES])[0]) for r in records]
    rng = np.random.default_rng(seed)
    index_by_sex = {
        sex: np.flatnonzero([p["sex"] == sex for p in radar_profiles]) for sex in {p["sex"] for p in radar_profiles}
    }
    fake = Faker(LOCALE)
    # Company domains handed out so far, so a unique-domain variant never gives two stories the same one.
    used_domains: set[str] = set()
    counts, missing, ambiguous, swaps = Counter(), 0, 0, 0
    # Type-error variants only: the tool's label shares, the labels drawn and the stories kept consistent.
    shares = (
        label_shares(SCRUBBER_BY_TYPE_ERROR_VARIANT[variant], confusion_dir)
        if variant in SCRUBBER_BY_TYPE_ERROR_VARIANT
        else {}
    )
    label_counts: Counter[tuple[str, str]] = Counter()
    consistent_stories = 0
    rows = []
    for index, record in enumerate(records):
        pairs = json.loads(record[LEDGER])
        kinds = [known_type(pair["original"], story_profiles[record["user_id"]]) for pair in pairs]
        typed = [kind for kind in dict.fromkeys(kinds) if kind != UNTYPED]
        if variant == "faker":
            fake.seed_instance(seed + index)
            sex = radar_profiles[index]["sex"]
            new_by_kind = {
                kind: faker_value(fake, kind, pair["original"], sex)
                for pair, kind in zip(pairs, kinds, strict=True)
                if kind != UNTYPED
            }
        elif variant in SCRUBBER_BY_TYPE_ERROR_VARIANT:
            new_by_kind = {}  # Filled below, once the spans are placed and labeled.
        elif variant in EMAIL_STYLE_BY_VARIANT:
            fake.seed_instance(seed + index)
            ipv6 = any(":" in pair["original"] for pair, kind in zip(pairs, kinds, strict=True) if kind == "ip_address")
            person = faker_person(
                fake,
                radar_profiles[index]["sex"],
                ipv6=ipv6,
                style=EMAIL_STYLE_BY_VARIANT[variant],
                used_domains=used_domains,
                domain_rng=random.Random(seed + index),
            )
            new_by_kind = {kind: person[kind] for kind in typed}
        else:
            draw = donor_values if variant == "mixed_profiles" else one_donor_values
            new_by_kind = draw(
                radar_profiles, index_by_sex, rng, index=index, kinds=typed, sex=radar_profiles[index]["sex"]
            )
        typed_pairs = [
            (pair["original"], pair["replacement"], kind)
            for pair, kind in zip(pairs, kinds, strict=True)
            if kind != UNTYPED and pair["replacement"]
        ]
        true_spans, ambiguous_here = swap_positions(
            record["text"], record["scrubbed_text"], typed_pairs, (pair["original"] for pair in pairs)
        )
        ledger_by_kind = new_by_kind
        if variant in SCRUBBER_BY_TYPE_ERROR_VARIANT:
            labels = draw_labels(true_spans, shares, rng)
            fake.seed_instance(seed + index)
            sex = radar_profiles[index]["sex"]
            spans, new_by_kind, consistent = type_error_values(
                true_spans,
                labels,
                profile_kind_by_label=PROFILE_KIND_BY_LABEL[SCRUBBER_BY_TYPE_ERROR_VARIANT[variant]],
                draw_donor=lambda kinds, one, i=index, sex=sex: (one_donor_values if one else donor_values)(
                    radar_profiles, index_by_sex, rng, index=i, kinds=kinds, sex=sex
                ),
                fake=fake,
            )
            label_counts.update(
                (CONFUSION_TYPE_BY_KIND[kind], label) for (*_, kind), label in zip(true_spans, labels, strict=True)
            )
            consistent_stories += consistent
            # The ledger keeps one replacement per original: the value written at its first span.
            ledger_by_kind = {}
            for (*_, key), (*_, kind) in zip(spans, true_spans, strict=True):
                ledger_by_kind.setdefault(kind, new_by_kind[key])
        else:
            spans = true_spans
        scrubbed = apply_spans(record["scrubbed_text"], spans, new_by_kind)
        placed = Counter(kind for *_, kind in true_spans)
        missing += sum(1 for _, _, kind in typed_pairs if not placed[kind])
        ambiguous += ambiguous_here
        swaps += len(spans)
        counts.update(kinds)
        ledger = [
            {"original": pair["original"], "replacement": ledger_by_kind.get(kind, pair["replacement"])}
            for pair, kind in zip(pairs, kinds, strict=True)
        ]
        rows.append(record | {"scrubbed_text": scrubbed, LEDGER: json.dumps(ledger), TYPES_COLUMN: json.dumps(kinds)})
    swapped = sum(count for kind, count in counts.items() if kind != UNTYPED)
    if missing > MAX_MISSING_SHARE * swapped:
        raise RuntimeError(f"{missing} of {swapped} typed PII-RADAR values were not placed in its text")
    write_jsonl(rows, output)
    typer.echo(
        f"replaced spans by type: {dict(counts)}; typed {swapped}; typed but not placed {missing}; "
        f"values written in the text {swaps}; left unswapped as ambiguous {ambiguous}"
    )
    if variant in SCRUBBER_BY_TYPE_ERROR_VARIANT:
        drawn = pd.Series(label_counts).unstack(fill_value=0)
        counts_path = confusion_dir / SCRUBBER_BY_TYPE_ERROR_VARIANT[variant] / "replacement_counts.csv"
        drawn.to_csv(counts_path)
        typer.echo(f"labels drawn per type (spans):\n{drawn.to_string()}\n{counts_path.resolve()}")
        typer.echo(
            f"labels drawn per type (% of spans):\n{(100 * drawn.div(drawn.sum(axis=1), axis=0)).round(2).to_string()}"
        )
        typer.echo(f"stories with one consistent donor: {consistent_stories} of {len(records)}")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    app()
