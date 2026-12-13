"""People per benchmark document, counted from the gold spans alone.

PII-RADAR rewrites a document from ONE sampled profile -- one per piece of up to 8,192 tokens, one value per field -- and
its training folds every person of a template onto that profile, so every person a document names is rewritten to the
same identity. This module counts, per document and from the eval's re-anchored gold (`gold_anchor.anchor_record_spans`,
no scrubber output), how many people the gold annotates and how many profiles the document would need:

- *Persons* (`group_names`): the gold `PERSON_NAME` mentions grouped into the fewest people the gold allows.
  Whitespace-adjacent parts of different slots fuse into one name (Nemotron's `first_name` + `last_name`); a mention
  whose name tokens all occur in another mention is that person (`Mr. Smith` in `John Smith`), by substring in the
  scripts written without spaces (`健太郎` in `佐藤健太郎`); every remaining whole name is a person, and the remaining
  single parts pair up across slots -- a given name and a surname in separate form fields can be one person, two given
  names in one slot cannot -- adding the largest slot count. Transliterations (`Rahul Sharma` / `राहुल शर्मा`),
  inflected surnames and handles are not merged, so such a document reads one person too many.
- *Profiles needed*: the larger of the persons and the most distinct values of one identity kind (`IDENTITY_KINDS`,
  compared in `radar_conditioning.canonical` form): the K a set of one-value-per-field profiles needs so that no two
  distinct gold values have to share a surrogate. A person with a work and a private e-mail needs two as well.
- *Fields* (`FIELD_GROUPS`): the same distinct counts for every profile field the gold annotates, the
  quasi-identifiers and the address included (`OTHER_FIELDS`), read field by field instead of as whole profiles. A
  design that gives K values only to the first field groups (the names, then the e-mail, then the phone and IDs, then
  the address) and one to every other field covers a document when no other field holds two values
  (`design_need`); `needed_group` is the last group a document needs extended.

`load_frames` caches one row per document as parquet; `summary`, `kind_frame`, `coverage`, `field_frame` and
`design_coverage` aggregate it, and `distribution_figure`, `coverage_figure`, `needs_figure` and `design_figure` draw
it.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, BENCHMARKS_DIR
from ..common.plot_utils import FIGURE_SIZE_TWOCOL_IN, REFERENCE_LINE_STYLE
from ..common.text import strip_diacritics
from .eval import EVAL_VERSION, PARTIAL_SUFFIX, source_stamp
from .gold_anchor import DOTTED_HONORIFICS, HONORIFICS, anchor_record_spans
from .mask_coverage import BENCHMARK_HEADS
from .radar_conditioning import canonical
from .registry import (
    DOCUMENTS_FILENAME,
    EVAL_BENCHMARK_NAMES,
    PRIVASIS_ZERO_HARD,
    PRIVASIS_ZERO_VANILLA,
    SINGLE_PERSON_BENCHMARKS,
)
from .structural_checks import REFERENCE_DATE, calendar_day
from .units import NAME_STOP_TOKENS, ROLE_LOCAL_PARTS

# Bump when a counting rule or a column changes; every cached table is then rebuilt.
PERSONS_VERSION: Final = 2
CACHE_DIR: Final = BENCHMARK_EVAL_DIR / "persons"
CACHE_SUFFIX: Final = ".persons.parquet"
HEADER_KEY: Final = b"benchmark_persons"

# Complete-gold benchmarks first: their counts are the real ones, the single-person-gold ones are floors.
COMPLETE_GOLD_BENCHMARKS: Final = tuple(b for b in EVAL_BENCHMARK_NAMES if b not in SINGLE_PERSON_BENCHMARKS)
BENCHMARK_ORDER: Final = (
    *COMPLETE_GOLD_BENCHMARKS,
    *(b for b in EVAL_BENCHMARK_NAMES if b in SINGLE_PERSON_BENCHMARKS),
)
SINGLE_PERSON_MARK: Final = "†"

NAME_LABEL: Final = "PERSON_NAME"
IP_KIND: Final = "IP"
# The kinds a profile holds one value of that each identify one person, so a second distinct value needs a second
# profile. Address, city, postcode, country, age and sex are left out: people share them (one family's address) or
# they identify nobody. Both IP versions fill the profile's one `ip_address`.
IDENTITY_KINDS: Final = (
    "EMAIL",
    "USERNAME",
    "PHONE",
    "DOB",
    "CREDIT_CARD",
    "SSN",
    "NATIONAL_ID",
    "TAX_ID",
    "PASSPORT",
    "DRIVER_LICENSE",
    IP_KIND,
)
IDENTITY_KIND_BY_LABEL: Final = MappingProxyType(
    {**{kind: kind for kind in IDENTITY_KINDS if kind != IP_KIND}, "IPV4": IP_KIND, "IPV6": IP_KIND}
)
SEX_KIND: Final = "SEX"
AGE_KIND: Final = "AGE"
ADDRESS_KIND: Final = "ADDRESS"
CITY_KIND: Final = "CITY"
POSTCODE_KIND: Final = "POSTCODE"
COUNTRY_KIND: Final = "COUNTRY"
# The other profile fields the gold annotates. None identifies a person on its own, so the profiles reading leaves
# them out, but a profile holds one value of each, so two distinct ones in a document collapse onto it all the same.
# The state is not counted: Nemotron-PII writes one state both as `TX` and as `Texas`.
OTHER_FIELDS: Final = (SEX_KIND, AGE_KIND, ADDRESS_KIND, CITY_KIND, POSTCODE_KIND, COUNTRY_KIND)
OTHER_FIELD_BY_LABEL: Final = MappingProxyType(
    {
        "SEX": SEX_KIND,
        "GENDER": SEX_KIND,
        "AGE": AGE_KIND,
        "ADDRESS": ADDRESS_KIND,
        "STREET": ADDRESS_KIND,
        "CITY": CITY_KIND,
        "ZIPCODE": POSTCODE_KIND,
        "COUNTRY": COUNTRY_KIND,
    }
)
# pii-masking-300k's `SECADDRESS` (`Apt 42`, `Barracks 527`) is a unit designator PII-RADAR copies, no profile address.
NON_ADDRESS_SOURCE_LABELS: Final = frozenset({"secaddress"})
# Nemotron-PII and REDACT file states, counties and free locations (`Lyngby Campus, bygning 4`) under CITY.
NON_CITY_SOURCE_SUFFIXES: Final = ("state", "county", "location")
MAX_AGE: Final = 120
MALE: Final = "male"
FEMALE: Final = "female"
OTHER_SEX: Final = "other"
UNDISCLOSED: Final = "undisclosed"
# The folded spellings (`fold_value`) of the sexes and genders the gold writes: pii-masking-300k abbreviates them in
# five languages (`h` homme, `v` vrouw, `w` weiblich, `a` anders / autre / altro), REDACT writes them in 25 (`nő` folds
# to `no`; Devanagari and Thai lose their vowel signs). Any other value under a sex key (a name, an ID) is no sex.
SEX_BY_SPELLING: Final = MappingProxyType(
    {
        **dict.fromkeys(
            ("m", "male", "man", "mann", "mand", "h", "homme", "masculin", "masculine", "masculino", "masc",
             "generomasculino", "masculinocisgenero", "malecisgender", "maschio", "maschile", "mannlich", "erkek",
             "erk", "mies", "ferfi", "muz", "м", "мужской", "мужскогопола", "мужскойпол", "男", "男性", "남", "남성",
             "זכר", "ذكر", "ชาย", "เพศชาย", "परष"),
            MALE,
        ),
        **dict.fromkeys(
            ("f", "female", "woman", "w", "weiblich", "v", "vrouw", "femme", "femm", "feminin", "feminine",
             "femenino", "feminino", "sexofeminino", "femininacisgenero", "femmina", "femminile", "sexfemale",
             "zfemale", "k", "kadin", "kadi", "kvinna", "kvinne", "kvinde", "nainen", "zena", "no", "ж", "женский",
             "женскогопола", "женскомуполу", "女", "女性", "여", "여성", "נקבה", "أنثى", "หญง", "เพศหญง", "महल"),
            FEMALE,
        ),
        **dict.fromkeys(
            ("o", "a", "x", "other", "anders", "anderes", "autre", "altro", "otro", "divers", "nonbinary",
             "nonbinaire", "nonbinario", "nobinario", "naobinario", "nichtbinar", "nietbinair", "nembinaris",
             "genderqueer", "genderfluid", "genderdiverse", "gendernonconforming", "genderexpansive", "agender",
             "androgynous", "neutrois", "pangender", "polygender", "demiboy", "demigirl", "twospirit", "transgender",
             "trans"),
            OTHER_SEX,
        ),
        **dict.fromkeys(
            ("prefernottodisclose", "preferenepasdivulguer", "bevorzugekeineangabe", "keineangabe",
             "prefieronorevelar", "preferisconondivulgare", "verkiesomnietteonthullen", "verkiestomnietteonthullen",
             "verkiestnietbekendtemaken", "unknown", "na"),
            UNDISCLOSED,
        ),
    }
)
# A country code is at most three letters, and counts once with the country it abbreviates (`distinct_values`); the
# United Kingdom's codes do not pick out the letters of its name, so they are mapped onto it.
COUNTRY_CODE_LENGTH: Final = 3
COUNTRY_KEY_BY_CODE: Final = MappingProxyType({"gb": "unitedkingdom", "gbr": "unitedkingdom", "uk": "unitedkingdom"})
# Nemotron-PII writes field names as countries (`Destination Country`, `your country`).
COUNTRY_PLACEHOLDER: Final = "country"
DOB_LABEL: Final = "DOB"
EMAIL_LABEL: Final = "EMAIL"
USERNAME_LABEL: Final = "USERNAME"
# Privasis repeats a value inside a labelled spelling of it (`539284761` and `passport 539284761`), so a value found
# inside a longer one of its kind is that value; never for a date, an IP address (`10.0.0.1` in `10.0.0.12`), a sex
# (`male` in `female`) or an age.
WHOLE_VALUE_KINDS: Final = frozenset({DOB_LABEL, IP_KIND, SEX_KIND, AGE_KIND})
MIN_CONTAINED_KEY: Final = 4
MIN_BIRTH_YEAR: Final = 1900
DATE_GROUPS: Final = ("year", "month", "day")
DIGIT_GROUP_RE: Final = re.compile(r"\d+")
LOCAL_PART_SPLIT_RE: Final = re.compile(r"[._\-+]+")

BENCHMARK: Final = "benchmark"
POSITION: Final = "position"
SAMPLE_ID: Final = "sample_id"
LANGUAGE: Final = "language"
NAME_SPANS: Final = "name_spans"
NON_NAME_SPANS: Final = "non_name_spans"
MENTIONS: Final = "name_mentions"
PERSONS: Final = "persons"
PROFILES: Final = "profiles"
FRAME_COLUMNS: Final = (
    BENCHMARK,
    POSITION,
    SAMPLE_ID,
    LANGUAGE,
    NAME_SPANS,
    NON_NAME_SPANS,
    MENTIONS,
    PERSONS,
    *IDENTITY_KINDS,
    PROFILES,
    *OTHER_FIELDS,
)
READING: Final = "reading"
READINGS: Final = (PERSONS, PROFILES)
READING_NAMES: Final = MappingProxyType({PERSONS: "Persons (names)", PROFILES: "Profiles needed"})
KIND: Final = "kind"
KIND_COLUMNS: Final = (PERSONS, *IDENTITY_KINDS)


@dataclass(frozen=True)
class FieldGroup:
    """Profile fields a per-person profile carries together: a design extends the groups in `FIELD_GROUPS` order."""

    name: str
    columns: tuple[str, ...]


# From the name outwards: the sex goes with the name (a given name is gendered), the e-mail and the username are
# built from it, the phone, the birth date and the identifiers belong to the person, and the address is often shared.
FIELD_GROUPS: Final = (
    FieldGroup("Names, sex", (PERSONS, SEX_KIND)),
    FieldGroup("+ e-mail, username", (EMAIL_LABEL, USERNAME_LABEL)),
    FieldGroup(
        "+ phone, birth date, IDs",
        ("PHONE", DOB_LABEL, AGE_KIND, "CREDIT_CARD", "SSN", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE",
         IP_KIND),
    ),
    FieldGroup("+ address", (ADDRESS_KIND, CITY_KIND, POSTCODE_KIND, COUNTRY_KIND)),
)
FIELD_COLUMNS: Final = tuple(chain.from_iterable(group.columns for group in FIELD_GROUPS))
# Per field column, the number (from 1) of the group it belongs to.
GROUP_NUMBERS: Final = tuple(number for number, group in enumerate(FIELD_GROUPS, start=1) for _ in group.columns)
FIELD_NAMES: Final = MappingProxyType(
    {
        PERSONS: "Names (persons)",
        SEX_KIND: "Sex",
        EMAIL_LABEL: "E-mail",
        USERNAME_LABEL: "Username",
        "PHONE": "Phone",
        DOB_LABEL: "Birth date",
        AGE_KIND: "Age",
        "CREDIT_CARD": "Card",
        "SSN": "SSN",
        "NATIONAL_ID": "National ID",
        "TAX_ID": "Tax ID",
        "PASSPORT": "Passport",
        "DRIVER_LICENSE": "Driver licence",
        IP_KIND: "IP",
        ADDRESS_KIND: "Address",
        CITY_KIND: "City",
        POSTCODE_KIND: "Postcode",
        COUNTRY_KIND: "Country",
    }
)
FIELD: Final = "field"
GROUP: Final = "group"
DESIGN: Final = "design"
DEPTH: Final = "depth"
ONE_PROFILE: Final = "None (one profile)"
NEED_CATEGORIES: Final = (ONE_PROFILE, *(group.name for group in FIELD_GROUPS))
DESIGN_NAMES: Final = (*(group.name for group in FIELD_GROUPS[:-1]), f"{FIELD_GROUPS[-1].name} (whole profile)")

GIVEN: Final = "given"
SECOND_GIVEN: Final = "second given"
MIDDLE: Final = "middle"
PREFERRED: Final = "preferred"
FAMILY: Final = "family"
SECOND_FAMILY: Final = "second family"
THIRD_FAMILY: Final = "third family"
# The source labels (casefolded; exact, or the `_` suffix of a role key such as Privasis' `claimant_first_name`) of
# the spans that annotate one part of a name, and that part's slot. Every other name label annotates a whole name.
PART_SLOT_BY_SOURCE_LABEL: Final = MappingProxyType(
    {
        "first_name": GIVEN,
        "first_given_name": GIVEN,
        "givenname1": GIVEN,
        "givenname2": SECOND_GIVEN,
        "middle_name": MIDDLE,
        "preferred_name": PREFERRED,
        "last_name": FAMILY,
        "last_family_name": FAMILY,
        "lastname1": FAMILY,
        "lastname2": SECOND_FAMILY,
        "lastname3": THIRD_FAMILY,
    }
)
# Privasis-Zero files a few organisations, events and amounts under name keys (`initiative_name`, `facility_2_name`,
# `amount_paid_by_patient`); a name span whose source label holds one of these words names no person.
NON_PERSON_KEY_TOKENS: Final = frozenset(
    {
        "academy",
        "amount",
        "bake",
        "barge",
        "blog",
        "branch",
        "calls",
        "center",
        "centre",
        "circle",
        "collection",
        "company",
        "competition",
        "compound",
        "cooperative",
        "facility",
        "force",
        "form",
        "forum",
        "grant",
        "initiative",
        "journal",
        "library",
        "marathon",
        "movement",
        "order",
        "podcast",
        "prison",
        "protocol",
        "retreat",
        "scholarship",
        "summit",
        "test",
        "time",
        "trial",
        "union",
        "venture",
    }
)
SOURCE_LABEL_SPLIT_RE: Final = re.compile(r"[^0-9a-z]+")
# Privasis tags pronouns as names (`his`, `him`); they, the titles and the particles carry no name.
PRONOUNS: Final = frozenset(
    {"i", "me", "my", "mine", "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs", "we", "us",
     "our", "you", "your"}
)
NAME_SUFFIXES: Final = frozenset({"jr", "ii", "iii", "iv"})
STOP_TOKENS: Final = NAME_STOP_TOKENS | HONORIFICS | DOTTED_HONORIFICS | PRONOUNS | NAME_SUFFIXES
# A name value holding an `@` or a digit keeps only its head, the part before a descriptive tail (`Aileth Jørgensen,
# +45 …`, `Ervine Sakamoto (+1 guest)`, `Lanaysia Kim <lanaysia.kim1956@gmail.com>`, `刘明远(CUS-88421)`); a head that
# still holds one is an e-mail, a handle or an identifier under a name key, not a name. So is a URL.
NOT_A_NAME_RE: Final = re.compile(r"[@\d]")
NAME_TAIL_RE: Final = re.compile(r"[,;(\[</]|\s[–—-]\s")
URL_RE: Final = re.compile(r"://|\bwww\.", re.IGNORECASE)
# The lower-case words a name may hold (`Maria Luiza Nogueira de Andrade`); a value with two or more other lower-case
# words is a phrase (`my husband's`, `maternal aunt`, `"de Andrade," in honor of his mother`), not a name.
NAME_PARTICLES: Final = frozenset(
    {"de", "da", "do", "dos", "das", "di", "du", "del", "della", "dela", "der", "den", "des", "van", "von", "ter",
     "ten", "zu", "y", "e", "la", "le", "al", "el", "bin", "ibn", "bint", "abu", "af", "av"}
)
MAX_LOWERCASE_WORDS: Final = 1
WORD_EDGE_PUNCTUATION: Final = ".,;:'’\"`()"
# Scripts that write a name's parts without a space between them, so a part is found inside the whole by substring.
UNSPACED_SCRIPTS: Final = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI")
# Two name parts fuse when at most this many spaces (no line break, no punctuation) separate them.
MAX_FUSE_GAP: Final = 3
INLINE_SPACE: Final = " \t   　"

COVERAGE_QUANTILES: Final = (0.5, 0.9, 0.95, 0.99)
COLLAPSE_KS: Final = (1, 2, 3, 4)
COVERAGE_KS: Final = tuple(range(1, 11))
COVERAGE_GUIDES: Final = (0.9, 0.95, 0.99)
DESIGN_TABLE_KS: Final = (1, 2, 3, 4, 5)

BUCKETS: Final = ("1", "2", "3", "4", "5+")
# The dataviz reference blue at steps 250-650, validated as an ordinal ramp on the light surface (monotone lightness,
# visible steps, the light end at 2.06:1).
BUCKET_COLORS: Final = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
INK: Final = "#0b0b0b"
SURFACE: Final = "white"
BAR_HEIGHT: Final = 0.62
SEGMENT_GAP_PT: Final = 1.0
# The single-profile segment is labelled with its share when it is at least this wide.
MIN_LABEL_SHARE: Final = 0.12
BUCKET_TITLE: Final = "Persons or profiles per document"
# The paper rcParams put tick labels at 7 pt; the in-bar shares match them, the guide labels sit one point below so
# the 95 % and 99 % labels clear each other.
ANNOTATION_FONT_PT: Final = 7.0
GUIDE_FONT_PT: Final = 6.0
DISTRIBUTION_HEIGHT_IN: Final = 2.7
COVERAGE_HEIGHT_IN: Final = 2.9
Y_STEP: Final = 0.1
Y_MARGIN: Final = 0.02
Y_HEADROOM: Final = 0.02


@dataclass(frozen=True)
class LineStyle:
    color: str
    dashes: tuple[float, ...] | str
    marker: str


DASHED: Final = (4.0, 2.0)
SOLID: Final = ""
# The dataviz reference palette's first five categorical slots (adjacent CVD separation >= 9.1 on the light surface),
# one per benchmark family; the second configuration of a family is dashed, and every family has its own marker.
LINE_STYLE_BY_BENCHMARK: Final = MappingProxyType(
    {
        "nemotron_test": LineStyle("#2a78d6", SOLID, "o"),
        "pii_masking_300k_validation": LineStyle("#eb6834", SOLID, "s"),
        "redact_full": LineStyle("#1baf7a", SOLID, "^"),
        "privasis_zero_hard": LineStyle("#eda100", SOLID, "D"),
        "privasis_zero_vanilla": LineStyle("#eda100", DASHED, "D"),
        "spy_legal": LineStyle("#e87ba4", SOLID, "v"),
        "spy_medical": LineStyle("#e87ba4", DASHED, "v"),
    }
)
FALLBACK_LINE_STYLE: Final = LineStyle("#666666", (1.0, 1.0), "x")
# The bucket ramp again, one step per need: the lightest is the document one profile holds, the darkest the one whose
# address repeats. The design lines take the four darker steps, so a design and the need it meets share a color.
NEED_COLORS: Final = BUCKET_COLORS
DESIGN_COLORS: Final = BUCKET_COLORS[1:]
DESIGN_MARKERS: Final = ("o", "s", "^", "D")
NEED_TITLE: Final = "Fields the extra profiles need"
DESIGN_TITLE: Final = "Fields each of the K profiles holds\n(one value of every other field)"
# SPY's single-person gold is covered by one profile under every design.
DESIGN_FIGURE_BENCHMARKS: Final = (*COMPLETE_GOLD_BENCHMARKS, PRIVASIS_ZERO_HARD, PRIVASIS_ZERO_VANILLA)
DESIGN_COLUMNS: Final = 3
DESIGN_TICKS: Final = (1, 2, 4, 6, 8, 10)
NEEDS_HEIGHT_IN: Final = 2.5
DESIGN_HEIGHT_IN: Final = 3.8


# --- Names -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NameMention:
    """One name in a document: its text (fused parts joined by a space), its name tokens, and a single part's slot."""

    value: str
    tokens: frozenset[str]
    slot: str | None = None


@dataclass(frozen=True)
class NameGroups:
    """A document's name mentions after containment: the whole names left, and the single parts left per slot."""

    names: tuple[NameMention, ...]
    parts: Mapping[str, tuple[NameMention, ...]]

    @property
    def persons(self) -> int:
        """Every whole name is a person; the single parts pair up across slots, so the fullest slot adds its count."""
        return len(self.names) + max(map(len, self.parts.values()), default=0)


def part_slot(source_label: object) -> str | None:
    """The slot of a span that annotates one part of a name, from its source label; None for a whole name."""
    label = str(source_label or "").casefold()
    for suffix, slot in PART_SLOT_BY_SOURCE_LABEL.items():
        if label == suffix or label.endswith(f"_{suffix}"):
            return slot
    return None


def names_a_person(source_label: object) -> bool:
    """Whether a name key can name a person: Privasis' `initiative_name` or `facility_2_name` cannot."""
    return NON_PERSON_KEY_TOKENS.isdisjoint(SOURCE_LABEL_SPLIT_RE.split(str(source_label or "").casefold()))


def _is_name_char(char: str) -> bool:
    # Combining marks stay inside the token, so a Devanagari or Thai name is not split at its vowel signs.
    return char.isalpha() or unicodedata.category(char).startswith("M")


def _caseless(token: str) -> bool:
    return token.upper() == token.lower()


def name_tokens(value: str) -> frozenset[str]:
    """The tokens names are compared by: casefolded letter runs with Latin diacritics folded, minus titles,
    particles, pronouns and one-letter initials (a single character of a script without case, `王`, stays)."""
    folded = strip_diacritics(unicodedata.normalize("NFKC", value)).casefold()
    runs = "".join(char if _is_name_char(char) else " " for char in folded).split()
    return frozenset(run for run in runs if run not in STOP_TOKENS and (len(run) > 1 or _caseless(run)))


def _unspaced(token: str) -> bool:
    return all(unicodedata.name(char, "").startswith(UNSPACED_SCRIPTS) for char in token if char.isalpha())


def _token_in(token: str, tokens: frozenset[str]) -> bool:
    return token in tokens or (_unspaced(token) and any(token in other for other in tokens))


def _contained(small: frozenset[str], large: frozenset[str]) -> bool:
    return all(_token_in(token, large) for token in small)


def _lowercase_word(word: str) -> bool:
    letters = [char for char in word if char.isalpha()]
    return bool(letters) and all(char.islower() for char in letters)


def _phrase(text: str) -> bool:
    words = [word.strip(WORD_EDGE_PUNCTUATION) for word in text.split()]
    lowercase = [word for word in words if _lowercase_word(word) and word.casefold() not in NAME_PARTICLES]
    return len(lowercase) > MAX_LOWERCASE_WORDS


def name_values(value: str) -> tuple[str, ...]:
    """The names a `PERSON_NAME` value holds, usually one, none for a value that holds no name.

    A URL holds none. A value with an `@` or a digit is cut to its head (`NAME_TAIL_RE`) and holds none if the head
    still has one. A phrase (`NAME_PARTICLES`) is cut at its commas and brackets and keeps the parts that are no phrase
    (`my husband, Marek Kowalski` holds `Marek Kowalski`); a value that is no phrase stays whole (`Dubois, Marc`). A
    lower-case handle is a name (`lucas.devries` in a REDACT chat); a part with no name token left (a pronoun, a bare
    title, initials) is none.
    """
    text = unicodedata.normalize("NFKC", value).strip()
    if URL_RE.search(text):
        return ()
    if NOT_A_NAME_RE.search(text):
        text = NAME_TAIL_RE.split(text, maxsplit=1)[0].strip()
        if NOT_A_NAME_RE.search(text):
            return ()
    if _phrase(text):
        parts = [part.strip(WORD_EDGE_PUNCTUATION + INLINE_SPACE) for part in NAME_TAIL_RE.split(text)]
        return tuple(part for part in parts if part and not _phrase(part) and name_tokens(part))
    return (text,) if name_tokens(text) else ()


def is_name_span(span: Mapping[str, object]) -> bool:
    """Whether a `PERSON_NAME` gold span holds a name (`name_values`) under a key that can name a person."""
    return names_a_person(span.get("source_label")) and bool(name_values(str(span.get("value") or "")))


def _offsets(span: Mapping[str, object]) -> tuple[int, int] | None:
    start, end = span.get("start"), span.get("end")
    return (int(start), int(end)) if start is not None and end is not None else None  # type: ignore[call-overload]


def _inline_gap(text: str, left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Whether only a few spaces (no line break, no punctuation) separate two spans; touching spans count."""
    left_offsets, right_offsets = _offsets(left), _offsets(right)
    if left_offsets is None or right_offsets is None:
        return False
    end, start = left_offsets[1], right_offsets[0]
    return 0 <= start - end <= MAX_FUSE_GAP and not text[end:start].strip(INLINE_SPACE)


def _whole(value: str) -> NameMention:
    return NameMention(value=value, tokens=name_tokens(value))


def _flush(run: Sequence[tuple[Mapping[str, object], str]]) -> list[NameMention]:
    """A run of adjacent parts fuses into one whole name only when it holds two different slots: two adjacent given
    names (`Karen Sarah`) may be two people."""
    slots = [part_slot(span.get("source_label")) for span, _ in run]
    if len(run) > 1 and len(set(slots)) > 1:
        return [_whole(" ".join(value for _, value in run))]
    return [NameMention(value=value, tokens=name_tokens(value), slot=slot) for (_, value), slot in zip(run, slots)]


def name_mentions(spans: Iterable[Mapping[str, object]], text: str) -> list[NameMention]:
    """The names the document's `PERSON_NAME` spans hold, as mentions in text order, adjacent parts fused; a span
    holding several names gives each as a whole name."""

    def order(span: Mapping[str, object]) -> tuple[bool, int]:
        offsets = _offsets(span)
        return offsets is None, offsets[0] if offsets is not None else 0

    spans = sorted(
        (span for span in spans if span.get("label") == NAME_LABEL and names_a_person(span.get("source_label"))),
        key=order,
    )
    mentions: list[NameMention] = []
    run: list[tuple[Mapping[str, object], str]] = []
    for span in spans:
        values = name_values(str(span.get("value") or ""))
        if not values:
            continue
        is_part = len(values) == 1 and part_slot(span.get("source_label")) is not None
        if run and is_part and _inline_gap(text, run[-1][0], span):
            run.append((span, values[0]))
            continue
        mentions.extend(_flush(run))
        run = [(span, values[0])] if is_part else []
        if not is_part:
            mentions.extend(map(_whole, values))
    mentions.extend(_flush(run))
    return mentions


def group_names(mentions: Sequence[NameMention]) -> NameGroups:
    """The mentions after containment: a mention whose tokens all occur in a larger one is that person."""
    by_tokens: dict[frozenset[str], list[NameMention]] = defaultdict(list)
    for mention in mentions:
        by_tokens[mention.tokens].append(mention)
    # Largest first, so a mention is only ever absorbed by a larger one; of two spellings that contain each other
    # (possible by substring), the longer is kept.
    order = sorted(by_tokens, key=lambda tokens: (-sum(map(len, tokens)), -len(tokens), sorted(tokens)))
    kept: list[frozenset[str]] = []
    for tokens in order:
        if not any(_contained(tokens, other) for other in kept):
            kept.append(tokens)
    names: list[NameMention] = []
    parts: dict[str, list[NameMention]] = defaultdict(list)
    for tokens in kept:
        group = by_tokens[tokens]
        whole = [mention for mention in group if mention.slot is None]
        if whole:
            names.append(whole[0])
        else:
            parts[min(str(mention.slot) for mention in group)].append(group[0])
    return NameGroups(
        names=tuple(names), parts=MappingProxyType({slot: tuple(found) for slot, found in sorted(parts.items())})
    )


def count_persons(mentions: Sequence[NameMention]) -> int:
    """The fewest people the name mentions allow (see `group_names`)."""
    return group_names(mentions).persons


# --- Documents ---------------------------------------------------------------------------------------------------


def _birthdate_key(value: str, language: str | None) -> str:
    """The ISO day a birthdate names, '' when it names none between `MIN_BIRTH_YEAR` and `REFERENCE_DATE`: the date
    reader turns a national ID into a day in 2093. A year-first triple it cannot read (`1985년 3월 15일`) is read
    directly."""
    day = calendar_day(value, language)
    if day is None:
        groups = DIGIT_GROUP_RE.findall(value)
        if len(groups) != len(DATE_GROUPS) or len(groups[0]) != len(str(REFERENCE_DATE.year)):
            return ""
        try:
            day = date(*map(int, groups))
        except ValueError:
            return ""
    return day.isoformat() if MIN_BIRTH_YEAR <= day.year and day <= REFERENCE_DATE else ""


def _role_account(local_part: str) -> bool:
    tokens = [token for token in LOCAL_PART_SPLIT_RE.split(local_part) if token]
    return bool(tokens) and all(token in ROLE_LOCAL_PARTS or token.isdigit() for token in tokens)


def identity_key(label: str, value: str, language: str | None = None) -> str:
    """A gold value in the spelling-free form its distinct count is taken over, '' when it is no such value.

    `radar_conditioning.canonical` folds the spelling: `415-555-0100` and `(415) 555 0100` are one phone. A birthdate
    must name a calendar day (Privasis files ages, e-mails and the word `DOB` under it), read in the document's
    language; an e-mail must hold an `@` and a personal local part (not `notifications@` or `hr-team@`); and a
    username must be one word (Privasis files names and pronouns under it).
    """
    value = value.strip()
    if not value:
        return ""
    if label == DOB_LABEL:
        return _birthdate_key(value, language)
    if label == USERNAME_LABEL and (any(char.isspace() for char in value) or value.casefold() in PRONOUNS):
        return ""
    key = canonical(value, label)
    if label == EMAIL_LABEL:
        local, at, _ = key.rpartition("@")
        return key if at and local and not _role_account(local) else ""
    return key


def fold_value(value: str) -> str:
    """A value's letters and digits, NFKC-normalised, Latin diacritics folded and casefolded: `Bahnhofstraße 47`
    and `bahnhofstrasse 47` are one value."""
    folded = strip_diacritics(unicodedata.normalize("NFKC", value)).casefold()
    return "".join(char for char in folded if char.isalnum())


def _age_key(value: str) -> str:
    """The age a value states (in any script's digits), '' when it holds no single number from 1 to `MAX_AGE`:
    Privasis files dates and IDs under age keys."""
    groups = DIGIT_GROUP_RE.findall(value)
    age = int(groups[0]) if len(groups) == 1 else 0
    return str(age) if 0 < age <= MAX_AGE else ""


def other_field_key(field: str, value: str, source_label: object = None) -> str:
    """A gold value of one of the `OTHER_FIELDS` in the form its distinct count is taken over, '' when it is none:
    a sex in one of four classes (`SEX_BY_SPELLING`), an age as its number, a postcode only when it holds a digit,
    and no unit designator, state, county, free location or field name (`Destination Country`)."""
    source = str(source_label or "").casefold()
    if (field == ADDRESS_KIND and source in NON_ADDRESS_SOURCE_LABELS) or (
        field == CITY_KIND and source.endswith(NON_CITY_SOURCE_SUFFIXES)
    ):
        return ""
    if field == AGE_KIND:
        return _age_key(value)
    key = fold_value(value)
    if field == SEX_KIND:
        return SEX_BY_SPELLING.get(key, "")
    if field == POSTCODE_KIND and not any(char.isdigit() for char in key):
        return ""
    if field == COUNTRY_KIND:
        return "" if COUNTRY_PLACEHOLDER in key else COUNTRY_KEY_BY_CODE.get(key, key)
    return key


def _abbreviates(code: str, name: str) -> bool:
    """Whether `code` picks out letters of `name` in order: `es` España, `nl` Nederland, `ch` Schweiz."""
    letters = iter(name)
    return all(char in letters for char in code)


def _country_keys(unique: Sequence[str]) -> list[str]:
    """The country keys left once every code that abbreviates a spelled-out country of the document, or a longer
    code (`us` and `usa`), is dropped: a code may stand for that country, and the fewest countries are counted."""
    names = [key for key in unique if len(key) > COUNTRY_CODE_LENGTH]
    codes = [key for key in unique if len(key) <= COUNTRY_CODE_LENGTH]
    return names + [
        code
        for code in codes
        if not any(_abbreviates(code, name) for name in names)
        and not any(other != code and other.startswith(code) for other in codes)
    ]


def distinct_values(kind: str, keys: Iterable[str]) -> int:
    """How many different values one kind's keys name in a document: a key inside a longer one is that value
    (`WHOLE_VALUE_KINDS` aside), and a country code counts once with the country it abbreviates."""
    unique = sorted(set(keys), key=lambda key: (-len(key), key))
    if kind in WHOLE_VALUE_KINDS:
        return len(unique)
    if kind == COUNTRY_KIND:
        unique = _country_keys(unique)
    kept: list[str] = []
    for key in unique:
        if not (len(key) >= MIN_CONTAINED_KEY and any(key in other for other in kept)):
            kept.append(key)
    return len(kept)


def document_row(record: Mapping[str, object], benchmark: str, position: int) -> dict[str, object]:
    """One document's counts: its name spans, the persons they name, the distinct values of every identity kind,
    the profiles it needs, and the distinct values of every other profile field (`FRAME_COLUMNS`)."""
    anchored = anchor_record_spans(record, benchmark)
    spans: Sequence[Mapping[str, object]] = anchored.get("spans") or ()  # type: ignore[assignment]
    name_spans = [span for span in spans if span.get("label") == NAME_LABEL]
    mentions = name_mentions(name_spans, str(anchored.get("text") or ""))
    persons = count_persons(mentions)
    language = record.get("language")
    values: dict[str, set[str]] = defaultdict(set)
    for span in spans:
        label = str(span.get("label") or "")
        value = str(span.get("value") or "")
        kind = IDENTITY_KIND_BY_LABEL.get(label)
        if kind is not None and (key := identity_key(label, value, language)):  # type: ignore[arg-type]
            values[kind].add(key)
        field = OTHER_FIELD_BY_LABEL.get(label)
        if field is not None and (key := other_field_key(field, value, span.get("source_label"))):
            values[field].add(key)
    counts = {kind: distinct_values(kind, values[kind]) for kind in (*IDENTITY_KINDS, *OTHER_FIELDS)}
    return {
        BENCHMARK: benchmark,
        POSITION: position,
        SAMPLE_ID: str(record.get("sample_id", position)),
        LANGUAGE: record.get("language"),
        NAME_SPANS: len(name_spans),
        NON_NAME_SPANS: sum(not is_name_span(span) for span in name_spans),
        MENTIONS: len(mentions),
        PERSONS: persons,
        **counts,
        PROFILES: max(persons, *(counts[kind] for kind in IDENTITY_KINDS)),
    }


def benchmark_frame(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR) -> pd.DataFrame:
    """One row per exported document, keyed by position: Nemotron-PII repeats `sample_id`s."""
    documents = Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME
    rows = [document_row(record, benchmark, position) for position, record in enumerate(read_jsonl(documents))]
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


# --- Cache -------------------------------------------------------------------------------------------------------


def cache_path(benchmark: str, cache_dir: Path = CACHE_DIR) -> Path:
    return Path(cache_dir) / f"{benchmark}{CACHE_SUFFIX}"


def _header(documents: Path) -> dict[str, object]:
    return {
        "persons_version": PERSONS_VERSION,
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": source_stamp(documents),
    }


def _cached_header(target: Path) -> dict[str, object] | None:
    if not target.exists():
        return None
    raw = (pq.read_schema(target).metadata or {}).get(HEADER_KEY)
    return json.loads(raw) if raw is not None else None


def _write(frame: pd.DataFrame, target: Path, header: Mapping[str, object]) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {**(table.schema.metadata or {}), HEADER_KEY: json.dumps(header).encode("utf-8")}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target.with_name(target.name + PARTIAL_SUFFIX)
    pq.write_table(table.replace_schema_metadata(metadata), partial_path)
    os.replace(partial_path, target)


def is_cached(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR, cache_dir: Path = CACHE_DIR) -> bool:
    """Whether the benchmark's table was built from its current export under the current rules."""
    documents = Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME
    return _cached_header(cache_path(benchmark, cache_dir)) == _header(documents)


def build_and_write(benchmark: str, *, benchmarks_dir: Path = BENCHMARKS_DIR, cache_dir: Path = CACHE_DIR) -> None:
    """`benchmark_frame` into the benchmark's cache table (the process-pool job: nothing large travels back)."""
    documents = Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME
    _write(benchmark_frame(benchmark, benchmarks_dir=benchmarks_dir), cache_path(benchmark, cache_dir), _header(documents))


def load_frames(
    benchmarks: Iterable[str] = BENCHMARK_ORDER,
    *,
    workers: int = 1,
    benchmarks_dir: Path = BENCHMARKS_DIR,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
) -> pd.DataFrame:
    """One row per document of every benchmark; a benchmark whose table is missing or stale is counted first."""
    benchmarks = list(benchmarks)
    stale = [
        benchmark
        for benchmark in benchmarks
        if force or not is_cached(benchmark, benchmarks_dir=benchmarks_dir, cache_dir=cache_dir)
    ]
    build = partial(build_and_write, benchmarks_dir=Path(benchmarks_dir), cache_dir=Path(cache_dir))
    if workers > 1 and len(stale) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(stale))) as pool:
            list(pool.map(build, stale))
    else:
        for benchmark in stale:
            build(benchmark)
    frames = [pd.read_parquet(cache_path(benchmark, cache_dir)) for benchmark in benchmarks]
    if not frames:
        return pd.DataFrame(columns=list(FRAME_COLUMNS))
    return pd.concat(frames, ignore_index=True).reindex(columns=list(FRAME_COLUMNS))


# --- Aggregates --------------------------------------------------------------------------------------------------


def _order(frame: pd.DataFrame) -> list[str]:
    present = set(frame[BENCHMARK])
    return [b for b in BENCHMARK_ORDER if b in present] + sorted(present - set(BENCHMARK_ORDER))


def head(benchmark: str) -> str:
    """The benchmark's short name, marked when its gold annotates a single person per document."""
    return BENCHMARK_HEADS.get(benchmark, benchmark) + (
        SINGLE_PERSON_MARK if benchmark in SINGLE_PERSON_BENCHMARKS else ""
    )


def _identities(documents: pd.DataFrame, reading: str) -> np.ndarray:
    """Per document, the counts of distinct identities a profile slot must keep apart: the persons, plus every
    identity kind's values when reading the profiles needed."""
    columns = [PERSONS] if reading == PERSONS else [PERSONS, *IDENTITY_KINDS]
    return documents[columns].to_numpy(dtype=np.int64)


def collapsed_share(documents: pd.DataFrame, reading: str, k: int) -> float:
    """The share of the documents' distinct gold identities that `k` profiles must fold onto an already-used value:
    sum(max(n - k, 0)) / sum(n) over the documents and, for the profiles reading, the identity kinds."""
    identities = _identities(documents, reading)
    total = identities.sum()
    return float(np.clip(identities - k, 0, None).sum() / total) if total else math.nan


def _annotated(documents: pd.DataFrame, reading: str) -> np.ndarray:
    counts = documents[reading].to_numpy(dtype=np.int64)
    return counts[counts > 0]


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark and reading: the documents, those whose gold annotates anyone (`annotated`), the share of those
    holding two or more, the mean, the smallest K covering 50 / 90 / 95 / 99 % of them, the maximum, and the
    collapsed share at K = 1 ... 4."""
    rows = []
    for benchmark in _order(frame):
        documents = frame[frame[BENCHMARK].eq(benchmark)]
        for reading in READINGS:
            counts = _annotated(documents, reading)
            rows.append(
                {
                    BENCHMARK: benchmark,
                    READING: reading,
                    "documents": len(documents),
                    "annotated": len(counts),
                    "multi_share": float((counts > 1).mean()) if len(counts) else math.nan,
                    "mean": float(counts.mean()) if len(counts) else math.nan,
                    **{
                        f"k{round(100 * q)}": (
                            float(np.quantile(counts, q, method="inverted_cdf")) if len(counts) else math.nan
                        )
                        for q in COVERAGE_QUANTILES
                    },
                    "max": float(counts.max()) if len(counts) else math.nan,
                    **{f"collapsed_k{k}": collapsed_share(documents, reading, k) for k in COLLAPSE_KS},
                }
            )
    return pd.DataFrame(rows)


def kind_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark and kind (the persons, then every identity kind): the documents holding the kind, the share of
    them holding two or more distinct values, and the share of the documents needing two or more profiles in which
    the kind reaches that count (ties count for every kind reaching it)."""
    rows = []
    for benchmark in _order(frame):
        documents = frame[frame[BENCHMARK].eq(benchmark)]
        several = documents[documents[PROFILES] > 1]
        for kind in KIND_COLUMNS:
            present = documents[kind] > 0
            rows.append(
                {
                    BENCHMARK: benchmark,
                    KIND: kind,
                    "documents": int(present.sum()),
                    "multi_share": float((documents.loc[present, kind] > 1).mean()) if present.any() else math.nan,
                    "sets_profiles": (
                        float((several[kind] == several[PROFILES]).mean()) if len(several) else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def coverage(frame: pd.DataFrame, ks: Sequence[int] = COVERAGE_KS) -> pd.DataFrame:
    """Per benchmark, reading and K: the share of the annotated documents that K profiles cover, and the collapsed
    share of their identities."""
    rows = []
    for benchmark in _order(frame):
        documents = frame[frame[BENCHMARK].eq(benchmark)]
        for reading in READINGS:
            counts = _annotated(documents, reading)
            for k in ks:
                rows.append(
                    {
                        BENCHMARK: benchmark,
                        READING: reading,
                        "k": k,
                        "covered": float((counts <= k).mean()) if len(counts) else math.nan,
                        "collapsed": collapsed_share(documents, reading, k),
                    }
                )
    return pd.DataFrame(rows)


def summary_table(summary_frame: pd.DataFrame) -> pd.DataFrame:
    """`summary` to read: benchmark and reading as the index, shares in percent, the Ks as integers."""
    table = pd.DataFrame(
        {
            "documents": summary_frame["documents"],
            "with gold": summary_frame["annotated"],
            "≥ 2 (%)": 100 * summary_frame["multi_share"],
            "mean": summary_frame["mean"],
            **{f"K{round(100 * q)}": summary_frame[f"k{round(100 * q)}"] for q in COVERAGE_QUANTILES},
            "max": summary_frame["max"],
            **{f"collapsed K={k} (%)": 100 * summary_frame[f"collapsed_k{k}"] for k in COLLAPSE_KS},
        }
    )
    integers = ["documents", "with gold", *(f"K{round(100 * q)}" for q in COVERAGE_QUANTILES), "max"]
    table[integers] = table[integers].astype("Int64")
    table.index = pd.MultiIndex.from_arrays(
        [summary_frame[BENCHMARK].map(head), summary_frame[READING].map(READING_NAMES)], names=["benchmark", READING]
    )
    return table.round(2)


def kind_table(kinds: pd.DataFrame, column: str) -> pd.DataFrame:
    """One `kind_frame` column in percent: a row per kind, a column per benchmark."""
    order = _order(kinds)
    table = kinds.pivot(index=KIND, columns=BENCHMARK, values=column).reindex(index=list(KIND_COLUMNS), columns=order)
    table.index = [READING_NAMES[PERSONS] if kind == PERSONS else kind for kind in table.index]
    table.columns = [head(benchmark) for benchmark in table.columns]
    return (100 * table).round(1)


# --- Fields ------------------------------------------------------------------------------------------------------


def _field_counts(documents: pd.DataFrame) -> np.ndarray:
    return documents[list(FIELD_COLUMNS)].to_numpy(dtype=np.int64)


def with_fields(documents: pd.DataFrame) -> pd.DataFrame:
    """The documents whose gold holds a value of any profile field (`FIELD_COLUMNS`)."""
    return documents[(_field_counts(documents) > 0).any(axis=1)]


def needed_group(documents: pd.DataFrame) -> np.ndarray:
    """Per document, how far its extra profiles must reach: 0 when one profile holds every value, else the number
    (from 1) of the last field group (`FIELD_GROUPS`) with a field holding two or more distinct values."""
    repeated = _field_counts(documents) > 1
    return (repeated * np.asarray(GROUP_NUMBERS)).max(axis=1, initial=0)


def design_need(documents: pd.DataFrame, depth: int) -> np.ndarray:
    """Per document, the K a design needs that gives K values to every field of the first `depth` field groups and
    one value to every other field: the most distinct values of one of those fields (at least 1), inf when another
    field holds two or more."""
    counts = _field_counts(documents)
    inside = np.asarray(GROUP_NUMBERS) <= depth
    need = counts[:, inside].max(axis=1, initial=1).astype(float)
    need[(counts[:, ~inside] > 1).any(axis=1)] = math.inf
    return need


def design_coverage(frame: pd.DataFrame, ks: Sequence[int] = COVERAGE_KS) -> pd.DataFrame:
    """Per benchmark, design (`DESIGN_NAMES`: the first one, two, three or four field groups get K values) and K:
    the share of the documents with any profile field that the design covers; K = inf is the ceiling that no number
    of profiles lifts the design past."""
    rows = []
    for benchmark in _order(frame):
        documents = with_fields(frame[frame[BENCHMARK].eq(benchmark)])
        for depth, design in enumerate(DESIGN_NAMES, start=1):
            need = design_need(documents, depth)
            coverable = np.isfinite(need)
            for k in (*ks, math.inf):
                rows.append(
                    {
                        BENCHMARK: benchmark,
                        DESIGN: design,
                        DEPTH: depth,
                        "k": k,
                        "covered": float((coverable & (need <= k)).mean()) if len(need) else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def design_table(design_frame: pd.DataFrame, ks: Sequence[int] = DESIGN_TABLE_KS) -> pd.DataFrame:
    """`design_coverage` to read: a row per benchmark and design, the percent covered at every K of `ks` and with
    as many profiles as it takes (`any K`)."""
    rows = []
    for (benchmark, design), group in design_frame.groupby([BENCHMARK, DESIGN], sort=False):
        covered_by_k = dict(zip(group["k"], group["covered"], strict=True))
        rows.append(
            {
                BENCHMARK: head(benchmark),
                DESIGN: design,
                **{f"K={k}": 100 * covered_by_k[k] for k in ks},
                "any K": 100 * covered_by_k[math.inf],
            }
        )
    return pd.DataFrame(rows).set_index([BENCHMARK, DESIGN]).round(1)


def needs_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark (rows, display order), the share of its documents with any profile field in every need
    (`NEED_CATEGORIES`, columns): one profile holds them all, or the last field group the extra profiles need."""
    shares = {}
    for benchmark in _order(frame):
        needed = needed_group(with_fields(frame[frame[BENCHMARK].eq(benchmark)]))
        shares[benchmark] = [
            float((needed == number).mean()) if len(needed) else math.nan for number in range(len(NEED_CATEGORIES))
        ]
    return pd.DataFrame.from_dict(shares, orient="index", columns=list(NEED_CATEGORIES))


def field_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark and profile field (`FIELD_COLUMNS`): the documents holding the field, the share of them holding
    two or more distinct values, the smallest K covering 95 % of them, and -- among the documents holding it that also
    name two or more persons -- the share holding two or more (`with_persons`: how often the field repeats along with
    the names; none for the names themselves)."""
    rows = []
    for benchmark in _order(frame):
        documents = frame[frame[BENCHMARK].eq(benchmark)]
        several_persons = documents[PERSONS].to_numpy(dtype=np.int64) > 1
        for number, column in zip(GROUP_NUMBERS, FIELD_COLUMNS, strict=True):
            counts = documents[column].to_numpy(dtype=np.int64)
            present = counts > 0
            alongside = present & several_persons
            rows.append(
                {
                    BENCHMARK: benchmark,
                    GROUP: FIELD_GROUPS[number - 1].name,
                    FIELD: column,
                    "documents": int(present.sum()),
                    "multi_share": float((counts[present] > 1).mean()) if present.any() else math.nan,
                    "k95": (
                        float(np.quantile(counts[present], 0.95, method="inverted_cdf")) if present.any() else math.nan
                    ),
                    "with_persons": (
                        float((counts[alongside] > 1).mean()) if column != PERSONS and alongside.any() else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def field_table(fields: pd.DataFrame, column: str, *, percent: bool = True) -> pd.DataFrame:
    """One `field_frame` column: a row per field under its group, a column per benchmark; a share in percent, or a
    count (`percent=False`) as an integer."""
    table = fields.pivot(index=FIELD, columns=BENCHMARK, values=column).reindex(
        index=list(FIELD_COLUMNS), columns=_order(fields)
    )
    table.index = pd.MultiIndex.from_arrays(
        [[FIELD_GROUPS[number - 1].name for number in GROUP_NUMBERS], [FIELD_NAMES[field] for field in FIELD_COLUMNS]],
        names=[GROUP, FIELD],
    )
    table.columns = [head(benchmark) for benchmark in table.columns]
    return (100 * table).round(1) if percent else table.astype("Int64")


def _records_at(benchmark: str, positions: set[int], benchmarks_dir: Path) -> Iterator[tuple[int, dict]]:
    """The documents at `positions`, counted like `read_jsonl` (blank lines skipped), parsing only those lines."""
    documents = Path(benchmarks_dir) / benchmark / DOCUMENTS_FILENAME
    last = max(positions, default=-1)
    with documents.open(encoding="utf-8") as handle:
        position = -1
        for line in handle:
            if not line.strip():
                continue
            position += 1
            if position in positions:
                yield position, json.loads(line)
            if position >= last:
                return


def examples(
    frame: pd.DataFrame,
    benchmark: str,
    *,
    count: int = 2,
    min_persons: int = 2,
    benchmarks_dir: Path = BENCHMARKS_DIR,
) -> list[str]:
    """Printable accounts of `count` documents (spread over the file) whose gold names `min_persons` people or
    more: the whole names and the single parts left after containment, and the identity kinds with several values."""
    candidates = frame[frame[BENCHMARK].eq(benchmark) & frame[PERSONS].ge(min_persons)].sort_values(POSITION)
    if candidates.empty or count < 1:
        return []
    spread = np.linspace(0, len(candidates) - 1, num=min(count, len(candidates))).round().astype(int)
    picks = candidates.iloc[np.unique(spread)]
    records = dict(_records_at(benchmark, set(map(int, picks[POSITION])), Path(benchmarks_dir)))
    lines = []
    for row in picks.to_dict("records"):
        record = records[int(row[POSITION])]
        anchored = anchor_record_spans(record, benchmark)
        groups = group_names(name_mentions(anchored.get("spans") or (), str(anchored.get("text") or "")))  # type: ignore[arg-type]
        several = ", ".join(f"{kind} {row[kind]}" for kind in IDENTITY_KINDS if row[kind] > 1)
        lines.append(
            f"{head(benchmark)} #{row[POSITION]} [{row[LANGUAGE]}]: persons {row[PERSONS]}, profiles {row[PROFILES]}"
            + (f" ({several})" if several else "")
        )
        lines.append("  names: " + (" | ".join(mention.value for mention in groups.names) or "-"))
        for slot, mentions in groups.parts.items():
            lines.append(f"  {slot} parts: " + " | ".join(mention.value for mention in mentions))
    return lines


# --- Figures -----------------------------------------------------------------------------------------------------


def bucket(count: int) -> str:
    """The figure's bucket of a positive count: 1, 2, 3, 4 or 5+."""
    return BUCKETS[min(int(count), len(BUCKETS)) - 1]


def bucket_shares(frame: pd.DataFrame, reading: str) -> pd.DataFrame:
    """Per benchmark (rows, display order), the share of its annotated documents in every bucket (columns)."""
    annotated = frame[frame[reading] > 0]
    counts = pd.crosstab(annotated[BENCHMARK], annotated[reading].map(bucket))
    shares = counts.div(counts.sum(axis=1), axis=0)
    return shares.reindex(index=_order(frame), columns=list(BUCKETS), fill_value=0.0).fillna(0.0)


def distribution_figure(frame: pd.DataFrame) -> Figure:
    """People per document: a 100 % bar per benchmark splitting its annotated documents into 1, 2, 3, 4 and 5+, the
    persons from names left and the profiles needed right; the single-profile share is printed on its segment."""
    order = _order(frame)
    figure, axes = plt.subplots(
        1,
        len(READINGS),
        sharey=True,
        figsize=(FIGURE_SIZE_TWOCOL_IN[0], DISTRIBUTION_HEIGHT_IN),
        layout="constrained",
    )
    positions = np.arange(len(order))[::-1]
    for axis, reading in zip(axes, READINGS, strict=True):
        shares = bucket_shares(frame, reading)
        left = np.zeros(len(order))
        for name, color in zip(BUCKETS, BUCKET_COLORS, strict=True):
            widths = shares[name].to_numpy()
            bars = axis.barh(
                positions,
                widths,
                left=left,
                height=BAR_HEIGHT,
                color=color,
                edgecolor=SURFACE,
                linewidth=SEGMENT_GAP_PT,
                label=name,
            )
            if name == BUCKETS[0]:
                labels = [f"{100 * width:.0f}%" if width >= MIN_LABEL_SHARE else "" for width in widths]
                axis.bar_label(bars, labels=labels, label_type="center", color=INK, fontsize=ANNOTATION_FONT_PT)
            left += widths
        axis.set_title(READING_NAMES[reading])
        axis.set_xlim(0, 1)
        axis.set_xticks(np.linspace(0, 1, 5))
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.set_xlabel("Documents with gold")
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
    axes[0].set_yticks(positions, [head(benchmark) for benchmark in order])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, title=BUCKET_TITLE, loc="outside lower center", ncol=len(BUCKETS))
    return figure


def coverage_figure(coverage_frame: pd.DataFrame, *, guides: Sequence[float] = COVERAGE_GUIDES) -> Figure:
    """The share of the annotated documents that K profiles cover, over K: the persons from names left and the
    profiles needed right, a line per benchmark, dotted guides at 90 / 95 / 99 %."""
    order = _order(coverage_frame)
    names = [head(benchmark) for benchmark in order]
    styles = [LINE_STYLE_BY_BENCHMARK.get(benchmark, FALLBACK_LINE_STYLE) for benchmark in order]
    data = coverage_frame.assign(name=coverage_frame[BENCHMARK].map(head))
    covered = data["covered"].dropna()
    lower = max(0.0, math.floor((covered.min() - Y_MARGIN) / Y_STEP) * Y_STEP) if len(covered) else 0.0
    ks = sorted(data["k"].unique())
    figure, axes = plt.subplots(
        1,
        len(READINGS),
        sharey=True,
        figsize=(FIGURE_SIZE_TWOCOL_IN[0], COVERAGE_HEIGHT_IN),
        layout="constrained",
    )
    for axis, reading in zip(axes, READINGS, strict=True):
        for guide in guides:
            axis.axhline(guide, zorder=1, **REFERENCE_LINE_STYLE)
        sns.lineplot(
            data=data[data[READING].eq(reading)],
            x="k",
            y="covered",
            hue="name",
            style="name",
            hue_order=names,
            style_order=names,
            palette={name: style.color for name, style in zip(names, styles, strict=True)},
            dashes={name: style.dashes for name, style in zip(names, styles, strict=True)},
            markers={name: style.marker for name, style in zip(names, styles, strict=True)},
            markersize=4.5,
            markeredgecolor=SURFACE,
            markeredgewidth=0.6,
            ax=axis,
            legend=axis is axes[0],
        )
        axis.set_title(READING_NAMES[reading])
        axis.set_xticks(ks)
        axis.set_xlabel("Profiles per document (K)")
        axis.set_ylabel("Documents covered")
        axis.set_ylim(lower, 1.0 + Y_HEADROOM)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(axis="y")
    for guide in guides:
        axes[-1].annotate(
            f"{100 * guide:g}%",
            xy=(1.0, guide),
            xycoords=("axes fraction", "data"),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            color=REFERENCE_LINE_STYLE["color"],
            fontsize=GUIDE_FONT_PT,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    figure.legend(handles, labels, loc="outside lower center", ncol=math.ceil(len(labels) / 2))
    return figure


def needs_figure(frame: pd.DataFrame) -> Figure:
    """What one profile cannot hold: a 100 % bar per benchmark splitting its documents with any profile field into
    those one profile covers and, for the rest, the last field group their extra profiles need (`needed_group`); the
    shares of the one-profile and the names segments are printed when wide enough."""
    shares = needs_shares(frame)
    order = list(shares.index)
    figure, axis = plt.subplots(figsize=(FIGURE_SIZE_TWOCOL_IN[0], NEEDS_HEIGHT_IN), layout="constrained")
    positions = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for number, (name, color) in enumerate(zip(NEED_CATEGORIES, NEED_COLORS, strict=True)):
        widths = shares[name].to_numpy()
        bars = axis.barh(
            positions,
            widths,
            left=left,
            height=BAR_HEIGHT,
            color=color,
            edgecolor=SURFACE,
            linewidth=SEGMENT_GAP_PT,
            label=name,
        )
        if number <= 1:
            labels = [f"{100 * width:.0f}%" if width >= MIN_LABEL_SHARE else "" for width in widths]
            axis.bar_label(bars, labels=labels, label_type="center", color=INK, fontsize=ANNOTATION_FONT_PT)
        left += widths
    axis.set_yticks(positions, [head(benchmark) for benchmark in order])
    axis.set_xlim(0, 1)
    axis.set_xticks(np.linspace(0, 1, 5))
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.set_xlabel("Documents with a profile field")
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    figure.legend(title=NEED_TITLE, loc="outside lower center", ncol=len(NEED_CATEGORIES))
    return figure


def design_figure(
    design_frame: pd.DataFrame,
    *,
    benchmarks: Sequence[str] = DESIGN_FIGURE_BENCHMARKS,
    guides: Sequence[float] = COVERAGE_GUIDES,
) -> Figure:
    """The share of the documents with any profile field that K profiles cover when only the first field groups get
    K values (`design_coverage`): a panel per benchmark, a line per design from the names alone to the whole profile,
    dotted guides at 90 / 95 / 99 %; the legend fills the cell after the last panel."""
    data = design_frame[np.isfinite(design_frame["k"].astype(float)) & design_frame[BENCHMARK].isin(benchmarks)]
    present = [benchmark for benchmark in benchmarks if benchmark in set(data[BENCHMARK])]
    covered = data["covered"].dropna()
    lower = max(0.0, math.floor((covered.min() - Y_MARGIN) / Y_STEP) * Y_STEP) if len(covered) else 0.0
    rows = math.ceil((len(present) + 1) / DESIGN_COLUMNS)
    figure, axes = plt.subplots(
        rows,
        DESIGN_COLUMNS,
        sharey=True,
        squeeze=False,
        figsize=(FIGURE_SIZE_TWOCOL_IN[0], DESIGN_HEIGHT_IN),
        layout="constrained",
    )
    cells = list(axes.ravel())
    for axis, benchmark in zip(cells, present):
        for guide in guides:
            axis.axhline(guide, zorder=1, **REFERENCE_LINE_STYLE)
        sns.lineplot(
            data=data[data[BENCHMARK].eq(benchmark)],
            x="k",
            y="covered",
            hue=DESIGN,
            style=DESIGN,
            hue_order=DESIGN_NAMES,
            style_order=DESIGN_NAMES,
            palette=dict(zip(DESIGN_NAMES, DESIGN_COLORS, strict=True)),
            dashes=False,
            markers=dict(zip(DESIGN_NAMES, DESIGN_MARKERS, strict=True)),
            markersize=4.0,
            markeredgecolor=SURFACE,
            markeredgewidth=0.6,
            ax=axis,
            legend=axis is cells[0],
        )
        axis.set_title(head(benchmark))
        axis.set_xticks(DESIGN_TICKS)
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.set_ylim(lower, 1.0 + Y_HEADROOM)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(axis="y")
    # The guides are labelled once, right of the first row's last panel (shared y).
    labelled = cells[min(DESIGN_COLUMNS, len(present)) - 1]
    for guide in guides:
        labelled.annotate(
            f"{100 * guide:g}%",
            xy=(1.0, guide),
            xycoords=("axes fraction", "data"),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            color=REFERENCE_LINE_STYLE["color"],
            fontsize=GUIDE_FONT_PT,
        )
    handles, labels = cells[0].get_legend_handles_labels()
    cells[0].get_legend().remove()
    for axis in cells[len(present):]:
        axis.axis("off")
    cells[len(present)].legend(handles, labels, title=DESIGN_TITLE, loc="center", frameon=False)
    figure.supxlabel("Profiles per document (K)", fontsize=plt.rcParams["axes.labelsize"])
    figure.supylabel("Documents covered", fontsize=plt.rcParams["axes.labelsize"])
    return figure
