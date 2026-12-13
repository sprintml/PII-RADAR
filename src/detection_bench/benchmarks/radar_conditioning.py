"""Whether PII-RADAR writes the values of the profile it was conditioned on.

Each replaced gold span is compared with its document's conditioning profile, using stored fields and
kind-specific derived forms. Matching tries the intended type first (exact, reformatted, near copy), then sweeps other PII fields.
Cross-type matches and near copies are separate categories; per-span distances and fallback candidates are exported.
Near copies have normalized Levenshtein distance at most 0.3 after kind-specific normalization; dates and
short expected values are excluded. Only exact and reformatted matches count in the from-profile share.
Kept, deleted and ambiguous spans are outside this metric.

`provenance_validity` joins the verdict of `surrogate_outcomes` onto the rows of the verifiable kinds: whether the
surrogates PII-RADAR copied are valid, and the others.
"""

from __future__ import annotations

import hashlib
import ipaddress
from importlib.metadata import version
import multiprocessing
import os
import tempfile
import re
from collections.abc import Callable, Mapping, Sequence, Set
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phonenumbers
import seaborn
from matplotlib.figure import Figure
from rapidfuzz.distance import Levenshtein

from ..blind_mia.radar_slots import trim_candidate
from ..common.latex import (
    NA_REP,
    PAPER_STYLE,
    TableStyle,
    latex_table,
    pivot_table_latex,
)
from ..common.plot_utils import (
    FANCY_DATASET_NAMES,
    FIGURE_SIZE_TWOCOL_IN,
    FIGURE_WIDTH_ICLR_IN,
    RATE_CMAP,
)
from . import replaced_spans as rs
from .cost_frontier import OURS_COLOR
from . import structural_checks as sc
from . import surrogate_outcomes as so
from .registry import EVAL_BENCHMARK_NAMES, SPEC_BY_NAME
from .shapes import DIGIT_RE, email_underneath

# The profile field (or fields) a kind's slot is rewritten to, in the order the tables print the kinds. A kind absent
# here has no profile field -- an organization, an account number, a password -- and is not read: its surrogates could
# only ever be "not from the profile", which says nothing about the conditioning.
FIELDS_BY_KIND: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "PERSON_NAME": ("given_name", "last_name"),
        # A username has no field of its own; the local part of the e-mail is what PII-RADAR has to build one from.
        "USERNAME": ("email",),
        "EMAIL": ("email",),
        "PHONE": ("phone_number",),
        "ADDRESS": ("address",),
        "STREET": ("address",),
        "CITY": ("city",),
        "ZIPCODE": ("postcode",),
        "COUNTRY": ("country",),
        "DOB": ("date_of_birth",),
        "AGE": ("age",),
        "SEX": ("sex",),
        "GENDER": ("sex",),
        "CREDIT_CARD": ("credit_card_number",),
        "CVV": ("cvv",),
        # The profile has no SSN field: its national identifier is what a social-security slot is rewritten to.
        "SSN": ("national_id", "tax_id"),
        "NATIONAL_ID": ("national_id",),
        "TAX_ID": ("tax_id",),
        "PASSPORT": ("passport",),
        "DRIVER_LICENSE": ("driver_license",),
        "IPV4": ("ip_address",),
        "IPV6": ("ip_address",),
    }
)
# Kinds the profile has a field for that are still not read. An address span is a composite the benchmarks cut
# differently -- the house number and the street (Nemotron-PII, SPY), the whole postal address inside a phrase
# (Privasis-Zero, REDACT), a unit designator such as `Townhouse 612` (pii-masking-300k) -- and PII-RADAR rewrites one
# piece by piece: it writes the profile's number, postcode or city into the original address, keeps the original's
# `Suite 200`, or garbles the street. A whole-span comparison reads such partial copies as not from the profile. The
# parts a benchmark labels on their own (street, city, postcode) are read, and the field stays in the fallback sweep.
EXCLUDED_KINDS: Final = frozenset({"ADDRESS"})
PROFILE_KINDS: Final = tuple(
    kind for kind in FIELDS_BY_KIND if kind not in EXCLUDED_KINDS
)
# Fields present in profiles without an evaluated target kind still participate in the fallback.
SWEEP_FIELDS_BY_KIND: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {**FIELDS_BY_KIND, "STATE": ("state",), "CARD_EXPIRY": ("card_expiry",)}
)
# The kinds `surrogate_outcomes` also has a structural rule for, the ones `provenance_validity` can read.
VERIFIABLE_PROFILE_KINDS: Final = tuple(
    kind for kind in PROFILE_KINDS if kind in sc.VERIFIABLE_KINDS
)
KIND_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "PERSON_NAME": "Name",
        "USERNAME": "Username",
        "ADDRESS": "Address",
        "STREET": "Street",
        "CITY": "City",
        "ZIPCODE": "Postcode",
        "COUNTRY": "Country",
        "AGE": "Age",
        "SEX": "Sex",
        "GENDER": "Gender",
        "CVV": "CVV",
        "PASSPORT": "Passport",
        "DRIVER_LICENSE": "Driver licence",
        **so.KIND_NAMES,
    }
)
ALL_KINDS: Final = so.ALL_KINDS
ALL_KINDS_NAME: Final = "All kinds"
ALL_BENCHMARKS: Final = "all"
ALL_BENCHMARKS_NAME: Final = "All benchmarks"

EXACT: Final = "exact"
REFORMATTED: Final = "reformatted"
OTHER_FIELD: Final = "other_field"
NEAR_COPY: Final = "near_copy"
OTHER_FIELD_NEAR_COPY: Final = "other_field_near_copy"
UNRELATED: Final = "unrelated"
# Precedence order, and the order of the segments from the baseline up. Unrelated is last.
CATEGORIES: Final = (
    EXACT,
    REFORMATTED,
    NEAR_COPY,
    OTHER_FIELD,
    OTHER_FIELD_NEAR_COPY,
    UNRELATED,
)
FROM_PROFILE: Final = frozenset({EXACT, REFORMATTED})
# Reporting merge: own-type near copies count as a profile value; other-field near copies as another field.
NEAR_COPY_MERGE: Mapping[str, str] = MappingProxyType(
    {NEAR_COPY: REFORMATTED, OTHER_FIELD_NEAR_COPY: OTHER_FIELD}
)
MERGED_CATEGORIES: Final = (EXACT, REFORMATTED, OTHER_FIELD, UNRELATED)
CATEGORY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        EXACT: "Profile value, as written",
        REFORMATTED: "Profile value, reformatted",
        OTHER_FIELD: "Another profile field",
        OTHER_FIELD_NEAR_COPY: "Near copy of another profile field",
        NEAR_COPY: "Near copy of profile value",
        UNRELATED: "Not from the profile",
    }
)
# PII-RADAR's red from the paper's other figures (`cost_frontier.OURS_COLOR`), paler the further a value is from
# the profile value as written; a value not from the profile is grey.
CATEGORY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        EXACT: OURS_COLOR,
        REFORMATTED: "#E3687F",
        NEAR_COPY: "#EC97A7",
        OTHER_FIELD: "#F5C4CD",
        OTHER_FIELD_NEAR_COPY: "#FADDE2",
        UNRELATED: "#BDBDBD",
    }
)
# The legend's columns: two rows of two, so the legend is no wider than the figure and the saved file keeps the
# width the figure was drawn at.
LEGEND_COLUMNS: Final = 2
# A surrogate within this normalized Levenshtein distance of the profile value's canonical form is a near copy: at
# most three edits in ten characters.
NEAR_COPY_DISTANCE: Final = 0.3
# Dates have no near copies: two birth dates of the same year are three characters apart, whoever they belong to.
NEAR_COPY_KINDS: Final = frozenset(SWEEP_FIELDS_BY_KIND) - {"DOB", "CARD_EXPIRY"}
# Nor has a value of a few characters -- an age, a CVV, a sex -- where the distance is coarser than one edit.
MIN_NEAR_COPY_CHARS: Final = 4
# An `other field` match needs this many letters and digits, so an age or a sex never matches a surrogate by chance.
MIN_OTHER_FIELD_CHARS: Final = 4
SEED: Final = 0

OWN: Final = "own"
READINGS: Final = (OWN,)
READING_NAMES: Mapping[str, str] = MappingProxyType({OWN: "Its own profile"})
SPANS: Final = "n"
NO_FIELD: Final = "no_field"
# The values of the kind's fields in the document's own profiles, joined, for reading the rows.
EXPECTED: Final = "profile_value"
EXPECTED_SEPARATOR: Final = " | "
OWN_DISTANCE: Final = "own_profile_distance"
OTHER_DISTANCE: Final = "other_profile_distance"
OTHER_KIND: Final = "other_profile_kind"
OTHER_VALUE: Final = "other_profile_value"
VALIDITY: Final = "validity"
VALIDITY_REASON: Final = "validity_reason"
FROM_PROFILE_SHARE: Final = "from_profile"
COPIED: Final = "copied"
NOT_COPIED: Final = "not_copied"
EXAMPLES_PER_CELL: Final = 2
# A (benchmark, kind) cell needs this many replaced spans before its share is printed or drawn.
MIN_CELL_SPANS: Final = so.MIN_CELL_SPANS


def from_profile_categories(from_profile: Set[str]) -> tuple[str, ...]:
    """`CATEGORIES` that count as from the profile, in bar order."""
    unknown = set(from_profile) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown from-profile categories: {sorted(unknown)}")
    return tuple(category for category in CATEGORIES if category in from_profile)


def merge_category(category: str) -> str:
    """Fold a near-copy class into the profile-value or other-field class it belongs to."""
    return NEAR_COPY_MERGE.get(category, category)


def merge_near_copy_labels(frame: pd.DataFrame, *, reading: str = OWN) -> pd.DataFrame:
    """The frame with near-copy labels folded: own-type into reformatted, other-field into another field."""
    return frame.assign(**{reading: frame[reading].map(merge_category)})


def from_profile_title(
    from_profile: Set[str], *, merge_near_copies: bool = False
) -> str:
    """Short heatmap title for the categories that count as from the profile."""
    selected = set(from_profile)
    if merge_near_copies:
        return "profile value (near copies counted as correct)"
    if selected == set(FROM_PROFILE):
        return "exact + reformatted (excludes near copies)"
    return "selected profile-match categories"


def from_profile_colorbar(
    from_profile: Set[str], *, merge_near_copies: bool = False
) -> str:
    """Colorbar label for a heatmap of `from_profile`."""
    selected = set(from_profile)
    if merge_near_copies:
        return "Profile-value matches, including near copies (%)"
    if selected == set(FROM_PROFILE):
        return "Exact + reformatted matches within the intended PII type (%)"
    return "From-profile share (%)"


_ALNUM_RE = re.compile(r"[^\W_]+", re.UNICODE)
# A house number, and the two ways an address that states no postcode writes one (`08626 Mosinee Hill`,
# `Ulitsa Zhubanova 45`).
_NUMBER_RE = re.compile(r"\d[\w/-]*")
_NUMBER_FIRST_RE = re.compile(r"(?P<number>\d[\w/-]*)\s+(?P<street>\D.*?)")
_NUMBER_LAST_RE = re.compile(r"(?P<street>.*?\D)[\s,]+(?P<number>\d[\w/-]*)")
IP_KINDS: Final = frozenset({"IPV4", "IPV6"})
BAR_WIDTH: Final = 0.72
# The bar figures are wide and short so that they span a page: width over height.
BARS_ASPECT: Final = 2.6
# The pooled bar stands apart from the others by this much, in bar slots.
POOLED_GAP: Final = 0.6
BAR_LABEL_ROTATION: Final = 45
PANEL_HEIGHT_IN: Final = FIGURE_SIZE_TWOCOL_IN[1]
HEATMAP_CELL_IN: Final = 0.42
HEATMAP_PADDING_IN: Final = (2.4, 1.6)
FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300


def kind_name(kind: str) -> str:
    return ALL_KINDS_NAME if kind == ALL_KINDS else KIND_NAMES.get(kind, kind)


def benchmark_name(benchmark: str) -> str:
    """The name the eval tables print for a benchmark directory (`All benchmarks` for the pooled row)."""
    if benchmark == ALL_BENCHMARKS:
        return ALL_BENCHMARKS_NAME
    spec = SPEC_BY_NAME.get(benchmark)
    if spec is None:
        return benchmark
    return FANCY_DATASET_NAMES.get((spec.dataset, spec.data_type), benchmark)


# --- Rules ------------------------------------------------------------------------------------------------


def _alnum(value: str) -> str:
    return "".join(_ALNUM_RE.findall(value)).casefold()


def _digits(value: str) -> str:
    return "".join(DIGIT_RE.findall(value))


def _full_names(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The profile's name written as a benchmark may annotate it, given the profile states the parts separately."""
    given, last = profile.get("given_name", ""), profile.get("last_name", "")
    if not (given and last):
        return ()
    return (f"{given} {last}", f"{last} {given}", f"{last}, {given}")


def address_parts(address: str) -> tuple[str, str]:
    """The street and the house number of a profile address; the number is empty if the address states none.

    The profiles write an address one of two ways: the whole postal address, `street, number, postcode, city,
    country`, or just `number street` (`08626 Mosinee Hill`) where the profile states the postcode separately.
    """
    parts = [part.strip() for part in address.split(",")]
    if len(parts) >= 3 and _NUMBER_RE.fullmatch(parts[1]):
        return parts[0], parts[1]
    for pattern in (_NUMBER_FIRST_RE, _NUMBER_LAST_RE):
        match = pattern.fullmatch(address.strip())
        if match is not None:
            return match["street"].strip(), match["number"]
    return address.strip(), ""


def _address_forms(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The street with its house number written the ways a benchmark writes one, the street alone, and -- for a
    profile whose address is only a street and a number -- the postal address its other fields complete.

    A benchmark that annotates the house number and the street (Nemotron-PII, SPY) can only be read against the head
    of a full postal address; one that annotates the whole of it (Privasis-Zero, REDACT) against the field itself;
    one that annotates the street alone (pii-masking-300k) against the street.
    """
    address = profile.get("address", "")
    if not address:
        return ()
    street, number = address_parts(address)
    forms = [street]
    if number:
        forms += [f"{street}, {number}", f"{street} {number}", f"{number} {street}"]
    city, postcode = profile.get("city", ""), profile.get("postcode", "")
    if city and city not in address:
        forms.append(f"{address}, {city}")
        if postcode and postcode not in address:
            forms += [f"{address}, {postcode} {city}", f"{address}, {city} {postcode}"]
    return tuple(dict.fromkeys(form for form in forms if form and form != address))


def _email_local_part(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The local part of the profile's e-mail, the only username the profile offers (the address de-obfuscated
    first, since a profile may spell it `name[at]host`)."""
    email = profile.get("email", "")
    local = email_underneath(email).split("@", 1)[0] if email else ""
    return (local,) if local and local != email else ()


DerivedValues = Callable[[Mapping[str, str]], tuple[str, ...]]
# Values a kind is read against that the profile states in parts rather than as the benchmark annotates them.
DERIVED_BY_KIND: Mapping[str, DerivedValues] = MappingProxyType(
    {
        "PERSON_NAME": _full_names,
        "USERNAME": _email_local_part,
        "ADDRESS": _address_forms,
        "STREET": _address_forms,
    }
)


@lru_cache(maxsize=65536)
def canonical(value: str, kind: str, region: str | None = None) -> str:
    """The spelling-free form of a value of `kind`; `region` is the country a national-format phone number is read in."""
    text = trim_candidate(value)
    if kind == "EMAIL":
        return email_underneath(text).casefold()
    if kind == "PHONE":
        try:
            number = phonenumbers.parse(
                sc.with_area_code_parenthesis(text), region or sc.NANP_REGION
            )
        except phonenumbers.NumberParseException:
            return _digits(text)
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
    if kind == "CREDIT_CARD":
        return _digits(text)
    if kind == "CARD_EXPIRY":
        match = re.fullmatch(r"(\d{1,2})\s*[/.-]\s*(\d{2}|\d{4})", text)
        if match is not None:
            month, year = map(int, match.groups())
            if 1 <= month <= 12:
                return f"{year + 2000 if year < 100 else year:04d}-{month:02d}"
        match = re.fullmatch(r"(\d{4})\s*[/.-]\s*(\d{1,2})", text)
        if match is not None:
            year, month = map(int, match.groups())
            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}"
        return _alnum(text)
    if kind == "DOB":
        day = sc.calendar_day(text)
        return day.isoformat() if day is not None else text.casefold()
    if kind in IP_KINDS:
        try:
            return ipaddress.ip_address(text.split("%", 1)[0]).compressed
        except ValueError:
            return text.casefold()
    return _alnum(text)


def _same_value(
    surrogate: str, expected: str, kind: str, region: str | None, language: str | None
) -> bool:
    if kind == "DOB":
        # PII-RADAR often writes the profile's date in another language than the document's (`22. Julio 1959` in a German
        # document), which the document's language alone cannot parse; `canonical` reads a date without a language too.
        days = sc.calendar_days(surrogate, language) | sc.calendar_days(surrogate)
        return bool(days & sc.calendar_days(expected))
    return canonical(surrogate, kind, region) == canonical(expected, kind, region)


def edit_distance(
    surrogate: str, expected: str, kind: str, region: str | None
) -> float:
    """Normalized Levenshtein distance of the canonical forms; a phone number also by its digits as written, since a
    copy that lost a digit may no longer parse into the number its profile value does.
    """
    distance = Levenshtein.normalized_distance(
        canonical(surrogate, kind, region), canonical(expected, kind, region)
    )
    if kind == "PHONE":
        distance = min(
            distance,
            Levenshtein.normalized_distance(_digits(surrogate), _digits(expected)),
        )
    return distance


def _near_copy(surrogate: str, expected: str, kind: str, region: str | None) -> bool:
    if len(canonical(expected, kind, region)) < MIN_NEAR_COPY_CHARS:
        return False
    return edit_distance(surrogate, expected, kind, region) <= NEAR_COPY_DISTANCE


def expected_values(
    kind: str, profiles: Sequence[Mapping[str, str]]
) -> list[tuple[str, str | None]]:
    """Every value of `kind` the document's profiles offer -- the fields and the derived forms -- with its region."""
    values: list[tuple[str, str | None]] = []
    derive = DERIVED_BY_KIND.get(kind)
    for profile in profiles:
        region = profile.get(rs.PROFILE_REGION_FIELD)
        values += [
            (value, region)
            for field in SWEEP_FIELDS_BY_KIND[kind]
            if (value := profile.get(field))
        ]
        if derive is not None:
            values += [(value, region) for value in derive(profile) if value]
    return values


@dataclass(frozen=True)
class ProfileCandidate:
    kind: str
    value: str
    region: str | None
    normalized: str
    digits: str


@dataclass(frozen=True)
class ProfileMatch:
    category: str
    own_distance: float | None
    other_distance: float | None = None
    other_kind: str | None = None
    other_value: str | None = None


ProfileKey = tuple[tuple[tuple[str, str], ...], ...]


def _profile_key(profiles: Sequence[Mapping[str, str]]) -> ProfileKey:
    return tuple(tuple(sorted(profile.items())) for profile in profiles)


@lru_cache(maxsize=4096)
def _expected_values(key: ProfileKey, kind: str) -> tuple[tuple[str, str | None], ...]:
    return tuple(
        dict.fromkeys(expected_values(kind, [dict(profile) for profile in key]))
    )


@lru_cache(maxsize=4096)
def _candidates(key: ProfileKey, kind: str) -> tuple[ProfileCandidate, ...]:
    """Compile each document/kind once; bounded caches also support a full benchmark run."""
    return tuple(
        ProfileCandidate(
            kind,
            value,
            region,
            canonical(value, kind, region),
            _digits(value) if kind == "PHONE" else "",
        )
        for value, region in _expected_values(key, kind)
    )


@lru_cache(maxsize=1024)
def _other_candidates(key: ProfileKey, kind: str) -> tuple[ProfileCandidate, ...]:
    own_fields = set(FIELDS_BY_KIND[kind])
    candidates = []
    seen = set()
    normalization_families = {
        "PHONE": "PHONE",
        "DOB": "DOB",
        "EMAIL": "EMAIL",
        "IPV4": "IP",
        "IPV6": "IP",
        "CREDIT_CARD": "CREDIT_CARD",
        "CARD_EXPIRY": "CARD_EXPIRY",
    }
    remaining = tuple(
        tuple((field, value) for field, value in profile if field not in own_fields)
        for profile in key
    )
    for other_kind, fields in SWEEP_FIELDS_BY_KIND.items():
        # Shared fields (e.g. SSN/national ID) are already tested within the intended type.
        if not set(fields) - own_fields:
            continue
        candidate_key = remaining if own_fields.intersection(fields) else key
        for candidate in _candidates(candidate_key, other_kind):
            # Alias kinds with identical normalization need only one distance calculation.
            signature = (
                candidate.value,
                candidate.region,
                candidate.normalized,
                normalization_families.get(other_kind, "ALNUM"),
            )
            if signature not in seen:
                seen.add(signature)
                candidates.append(candidate)
    return tuple(candidates)


def _could_be_date(text: str) -> bool:
    """Cross-type date parsing requires numeric day/year components (or an eight-digit compact date).

    This avoids multilingual dateparser searches for names, e-mails and identifiers. Written-out-number
    dates are outside the fallback's format support; own-type DOB matching retains the existing parser.
    """
    numbers = re.findall(r"\d+", text)
    if "@" in text:
        return False
    if len(numbers) == 1:
        return len(numbers[0]) == 8
    # Calendar dates have two or three numeric components of at most four digits.
    # Also allow ISO date-times, whose time adds further components.
    return (
        2 <= len(numbers) <= 3 and all(len(number) <= 4 for number in numbers)
    ) or bool(re.match(r"^\d{4}-\d{1,2}-\d{1,2}[T ]\d{1,2}:", text))


def _distances(
    text: str,
    candidates: Sequence[ProfileCandidate],
    language: str | None,
    *,
    cross_type: bool = False,
):
    """Normalize the surrogate once per distinct type/region, then use RapidFuzz's native distance."""
    normalized = {}
    digits = None
    days = None
    for candidate in candidates:
        if cross_type and candidate.kind == "DOB" and not _could_be_date(text):
            yield Levenshtein.normalized_distance(
                text.casefold(), candidate.normalized
            ), candidate
            continue
        key = (candidate.kind, candidate.region)
        if key not in normalized:
            normalized[key] = canonical(text, *key)
        distance = Levenshtein.normalized_distance(
            normalized[key], candidate.normalized
        )
        if candidate.kind == "PHONE":
            if digits is None:
                digits = _digits(text)
            distance = min(
                distance, Levenshtein.normalized_distance(digits, candidate.digits)
            )
        elif candidate.kind == "DOB":
            if days is None:
                days = sc.calendar_days(text, language)
            if days & sc.calendar_days(candidate.value):
                distance = 0.0
        yield distance, candidate


@lru_cache(maxsize=8192)
def _match_profile(
    text: str, kind: str, key: ProfileKey, language: str | None
) -> ProfileMatch:
    if any(text == value for value, _ in _expected_values(key, kind)):
        return ProfileMatch(EXACT, 0.0)
    values = _candidates(key, kind)
    distances = list(_distances(text, values, language))
    own_distance = min((distance for distance, _ in distances), default=None)
    # Phone edit distance can be zero for equal local digits in different country contexts;
    # preserve the original canonical/date equality rule for reformatted matches.
    if any(
        _same_value(text, candidate.value, kind, candidate.region, language)
        for candidate in values
    ):
        return ProfileMatch(REFORMATTED, 0.0)
    if kind in NEAR_COPY_KINDS and any(
        distance <= NEAR_COPY_DISTANCE
        and len(candidate.normalized) >= MIN_NEAR_COPY_CHARS
        for distance, candidate in distances
    ):
        return ProfileMatch(NEAR_COPY, own_distance)

    others = list(
        _distances(text, _other_candidates(key, kind), language, cross_type=True)
    )
    if not others:
        return ProfileMatch(UNRELATED, own_distance)
    distance, closest = min(others, key=lambda item: item[0])
    category = UNRELATED
    # Keep the existing short-field guard against accidental age/sex/CVV matches.
    long_enough = len(_alnum(text)) >= MIN_OTHER_FIELD_CHARS
    eligible = [
        (d, c)
        for d, c in others
        if long_enough and len(_alnum(c.value)) >= MIN_OTHER_FIELD_CHARS
    ]
    equal = [
        (d, c)
        for d, c in eligible
        if text == c.value
        or (
            (c.kind != "DOB" or _could_be_date(text))
            and _same_value(text, c.value, c.kind, c.region, language)
        )
    ]
    near = [
        (d, c)
        for d, c in eligible
        if c.kind in NEAR_COPY_KINDS
        and len(c.normalized) >= MIN_NEAR_COPY_CHARS
        and d <= NEAR_COPY_DISTANCE
    ]
    if equal:
        category = OTHER_FIELD
        distance, closest = min(equal, key=lambda item: item[0])
    elif near:
        category = OTHER_FIELD_NEAR_COPY
        distance, closest = min(near, key=lambda item: item[0])
    return ProfileMatch(category, own_distance, distance, closest.kind, closest.value)


def match_profile(
    surrogate: str,
    kind: str,
    profiles: Sequence[Mapping[str, str]],
    *,
    language: str | None = None,
) -> ProfileMatch:
    """Try the intended type first, then sweep other PII fields of the same document's profiles.

    The fallback uses each candidate's type for normalization. Its nearest distance is reported even when
    above the threshold; missing distances mean that no candidate was available or the sweep was skipped.
    """
    return _match_profile(
        trim_candidate(surrogate), kind, _profile_key(profiles), language
    )


def categorize(
    surrogate: str,
    kind: str,
    profiles: Sequence[Mapping[str, str]],
    *,
    language: str | None = None,
) -> str:
    return match_profile(surrogate, kind, profiles, language=language).category


def profile_values(kind: str, profiles: Sequence[Mapping[str, str]]) -> list[str]:
    """The values of the fields the kind is rewritten to, in the document's profiles (the derived forms left out)."""
    return [
        value
        for profile in profiles
        for field in FIELDS_BY_KIND[kind]
        if (value := profile.get(field))
    ]


def has_field(kind: str, profiles: Sequence[Mapping[str, str]]) -> bool:
    """Whether any of the document's profiles states a field the kind is rewritten to."""
    return bool(profile_values(kind, profiles))


# --- Frames -----------------------------------------------------------------------------------------------


DocumentKey = tuple[str, str, str]


def _document_key(
    benchmark: object, scrubber: object, sample_id: object
) -> DocumentKey:
    return str(benchmark), str(scrubber), str(sample_id)


def document_keys(frame: pd.DataFrame) -> list[DocumentKey]:
    """Use source row identity; legacy frames are safe only with unique sample IDs."""
    identity = rs.RECORD_ID if rs.RECORD_ID in frame else rs.SAMPLE_ID
    if frame[identity].isna().any():
        raise ValueError("Missing document identity; rebuild replaced-span caches")
    return [
        _document_key(*row)
        for row in zip(
            frame[rs.BENCHMARK], frame[rs.SCRUBBER], frame[identity], strict=True
        )
    ]


def parsed_profiles(profiles: pd.DataFrame) -> dict[DocumentKey, list[dict[str, str]]]:
    keys = document_keys(profiles)
    if len(set(keys)) != len(keys):
        raise ValueError(
            "Duplicate profile document keys; rebuild replaced-span caches with record_id"
        )
    return dict(
        zip(keys, (rs.profiles_of(raw) for raw in profiles[rs.PROFILES]), strict=True)
    )


def with_validity(rows: pd.DataFrame) -> pd.DataFrame:
    """`rows` with the `surrogate_outcomes` verdict of their surrogate, NA for the kinds that have no structural rule.

    A frame that already carries the verdict (`surrogate_outcomes.Outcomes.spans`) keeps it under the names this
    module uses, so the check reads the same judgement the validity section printed.
    """
    rows = rows.rename(columns={so.CATEGORY: VALIDITY, so.REASON: VALIDITY_REASON})
    if VALIDITY in rows:
        return rows
    verifiable = rows[rs.LABEL].isin(sc.VERIFIABLE_KINDS)
    verdicts = so.classify(rows[verifiable], value=rs.SURROGATE)
    return rows.assign(
        **{VALIDITY: verdicts[so.CATEGORY], VALIDITY_REASON: verdicts[so.REASON]}
    )


MATCH_BATCH_SIZE: Final = 2048


def _match_batch(task: tuple[pd.DataFrame, list[DocumentKey], dict]) -> pd.DataFrame:
    rows, keys, lookup = task
    rows = with_validity(rows)
    matches, expected = [], []

    @lru_cache(maxsize=1024)
    def profile_key(key: DocumentKey) -> ProfileKey:
        return _profile_key(lookup[key])

    for key, surrogate, kind, language in zip(
        keys, rows[rs.SURROGATE], rows[rs.LABEL], rows[rs.LANGUAGE], strict=True
    ):
        language = None if pd.isna(language) else str(language)
        own_profiles = lookup[key]
        matches.append(
            _match_profile(
                trim_candidate(str(surrogate)), kind, profile_key(key), language
            )
        )
        expected.append(EXPECTED_SEPARATOR.join(profile_values(kind, own_profiles)))
    return (
        rows.assign(
            **{
                OWN: [match.category for match in matches],
                EXPECTED: expected,
                OWN_DISTANCE: [match.own_distance for match in matches],
                OTHER_DISTANCE: [match.other_distance for match in matches],
                OTHER_KIND: [match.other_kind for match in matches],
                OTHER_VALUE: [match.other_value for match in matches],
                NO_FIELD: [not value for value in expected],
            }
        )
        .astype(
            {
                OWN_DISTANCE: "float64",
                OTHER_DISTANCE: "float64",
                OTHER_KIND: "string",
                OTHER_VALUE: "string",
                VALIDITY: "string",
                VALIDITY_REASON: "string",
            }
        )
        .reset_index(drop=True)
    )


def conditioning_frame(
    spans: pd.DataFrame,
    profiles: pd.DataFrame,
    *,
    kinds: Sequence[str],
    seed: int = SEED,
    workers: int = 1,
) -> pd.DataFrame:
    """Evaluate replaced spans, using independent ordered batches when workers > 1.

    Profile identities are validated before dispatch. Only the profiles required by a batch are sent to
    its worker; all pieces of each document remain available. The serial path has identical semantics.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    lookup = parsed_profiles(profiles)
    if (rs.RECORD_ID in spans) != (rs.RECORD_ID in profiles):
        raise ValueError(
            "Incompatible document identities; rebuild replaced-span caches"
        )
    keys = document_keys(spans)
    kinds = frozenset(kinds)
    keep = [
        key in lookup and label in kinds
        for key, label in zip(keys, spans[rs.LABEL], strict=True)
    ]
    rows = spans.loc[keep]
    kept_keys = [key for key, kept in zip(keys, keep, strict=True) if kept]
    if workers == 1 or len(rows) < 2 * workers * MATCH_BATCH_SIZE:
        return _match_batch((rows, kept_keys, lookup))

    def batches():
        for start in range(0, len(rows), MATCH_BATCH_SIZE):
            batch_keys = kept_keys[start : start + MATCH_BATCH_SIZE]
            yield rows.iloc[start : start + MATCH_BATCH_SIZE], batch_keys, {
                key: lookup[key] for key in set(batch_keys)
            }

    count = min(workers, (len(rows) + MATCH_BATCH_SIZE - 1) // MATCH_BATCH_SIZE)
    # Forkserver avoids forking the notebook's multithreaded kernel. It also works after plotting has started.
    with ProcessPoolExecutor(
        max_workers=count, mp_context=multiprocessing.get_context("forkserver")
    ) as pool:
        return pd.concat(pool.map(_match_batch, batches()), ignore_index=True)


def _frame_cache_path(
    spans: pd.DataFrame, profiles: pd.DataFrame, kinds: Sequence[str], cache_dir: Path
) -> Path:
    """Content-addressed cache: input values/order, schema, rules and reference date all participate."""
    digest = hashlib.sha256()
    for frame in (spans, profiles):
        digest.update(repr(tuple(zip(frame.columns, map(str, frame.dtypes)))).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    digest.update(repr((tuple(kinds), str(sc.REFERENCE_DATE))).encode())
    for package in ("rapidfuzz", "phonenumbers", "dateparser", "pandas"):
        digest.update(f"{package}:{version(package)}".encode())
    # Include direct evaluation dependencies, so changing a normalization or validity rule invalidates results.
    for module in (__file__, rs.__file__, sc.__file__, so.__file__):
        digest.update(Path(module).read_bytes())
    from . import shapes
    from ..blind_mia import radar_slots

    for module in (shapes, radar_slots):
        digest.update(Path(module.__file__).read_bytes())
    return Path(cache_dir) / f"{digest.hexdigest()}.parquet"


def cached_conditioning_frame(
    spans: pd.DataFrame,
    profiles: pd.DataFrame,
    *,
    kinds: Sequence[str],
    workers: int,
    seed: int = SEED,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    if workers < 1:
        raise ValueError("workers must be positive")
    path = (
        _frame_cache_path(spans, profiles, kinds, cache_dir)
        if cache_dir is not None
        else None
    )
    if path is not None and path.exists():
        return pd.read_parquet(path)
    frame = conditioning_frame(spans, profiles, kinds=kinds, seed=seed, workers=workers)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic publication lets simultaneous notebook runs safely share a cache directory.
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".parquet", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            frame.to_parquet(temporary_path, index=False)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return frame


def examples(
    frame: pd.DataFrame, *, per_cell: int = EXAMPLES_PER_CELL, seed: int = SEED
) -> pd.DataFrame:
    """A few rows per (kind, own category): the gold value, the surrogate and the profile's value, to read the rules by."""
    columns = [
        rs.BENCHMARK,
        rs.LABEL,
        OWN,
        rs.GOLD,
        rs.SURROGATE,
        EXPECTED,
        OWN_DISTANCE,
        OTHER_KIND,
        OTHER_VALUE,
        OTHER_DISTANCE,
        VALIDITY,
    ]
    sample = (
        frame.sample(frac=1.0, random_state=seed)
        .groupby([rs.LABEL, OWN], sort=False)
        .head(per_cell)
    )
    order = {kind: index for index, kind in enumerate(FIELDS_BY_KIND)}
    rank = {category: index for index, category in enumerate(CATEGORIES)}
    sample = sample.assign(
        _kind=sample[rs.LABEL].map(order), _category=sample[OWN].map(rank)
    )
    return sample.sort_values(["_kind", "_category"])[columns].reset_index(drop=True)


def _share_table(
    frame: pd.DataFrame,
    *,
    by: str,
    pooled: str,
    reading: str,
    order: Sequence[str],
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """Per `by` key (and the pooled key last): the share of replaced spans in each category of `reading`, and `n`."""
    data = frame[[by, reading]].dropna(subset=[reading])
    counts = (
        pd.concat([data, data.assign(**{by: pooled})])
        .groupby([by, reading])
        .size()
        .unstack(reading, fill_value=0)
    )
    counts = counts.reindex(columns=list(categories), fill_value=0)
    n = counts.sum(axis=1)
    table = counts.div(n.where(n > 0), axis=0).assign(**{SPANS: n.astype(int)})
    table.columns.name = None
    table.index.name = by
    return table.reindex(index=[*[key for key in order if key in table.index], pooled])


def share_table(
    frame: pd.DataFrame,
    *,
    reading: str = OWN,
    kinds: Sequence[str],
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """Per kind (and `ALL_KINDS` pooled): the share of replaced spans in each category of `reading`, and `n`."""
    return _share_table(
        frame,
        by=rs.LABEL,
        pooled=ALL_KINDS,
        reading=reading,
        order=kinds,
        categories=categories,
    )


def benchmark_share_table(
    frame: pd.DataFrame,
    *,
    reading: str = OWN,
    benchmarks: Sequence[str],
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """Per benchmark (and `ALL_BENCHMARKS` pooled): the same shares, over every kind the benchmark annotates."""
    return _share_table(
        frame,
        by=rs.BENCHMARK,
        pooled=ALL_BENCHMARKS,
        reading=reading,
        order=benchmarks,
        categories=categories,
    )


def _summary_table(
    frame: pd.DataFrame,
    *,
    by: str,
    pooled: str,
    order: Sequence[str],
    from_profile: Set[str] = FROM_PROFILE,
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    own = _share_table(
        frame, by=by, pooled=pooled, reading=OWN, order=order, categories=categories
    )
    fields = frame[[by, NO_FIELD]]
    no_field = (
        pd.concat([fields, fields.assign(**{by: pooled})]).groupby(by)[NO_FIELD].mean()
    )
    return pd.DataFrame(
        {
            f"{FROM_PROFILE_SHARE}_{OWN}": own[
                list(from_profile_categories(from_profile))
            ].sum(axis=1),
            EXACT: own[EXACT],
            NO_FIELD: no_field.reindex(own.index),
            SPANS: own[SPANS],
        }
    )


def summary_table(
    frame: pd.DataFrame,
    *,
    kinds: Sequence[str],
    from_profile: Set[str] = FROM_PROFILE,
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """Per kind: the share of surrogates that are the profile's value against their own profile, the exact share, the share whose profile lacks the field, and `n`."""
    return _summary_table(
        frame,
        by=rs.LABEL,
        pooled=ALL_KINDS,
        order=kinds,
        from_profile=from_profile,
        categories=categories,
    )


def benchmark_summary_table(
    frame: pd.DataFrame,
    *,
    benchmarks: Sequence[str],
    from_profile: Set[str] = FROM_PROFILE,
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """The same summary per benchmark: how much of each benchmark's replacement PII-RADAR takes from its profile."""
    return _summary_table(
        frame,
        by=rs.BENCHMARK,
        pooled=ALL_BENCHMARKS,
        order=benchmarks,
        from_profile=from_profile,
        categories=categories,
    )


def benchmark_kind_frame(
    frame: pd.DataFrame,
    *,
    benchmarks: Sequence[str],
    kinds: Sequence[str],
    reading: str = OWN,
    from_profile: Set[str] = FROM_PROFILE,
) -> pd.DataFrame:
    """Benchmark x kind (both with a pooled row and column): the profile-value share and the replaced spans behind it.

    A two-level column index, `from_profile` over the shares and `n` over the counts.
    """
    data = frame[[rs.BENCHMARK, rs.LABEL, reading]].dropna(subset=[reading])
    data = data.assign(**{FROM_PROFILE_SHARE: data[reading].isin(from_profile)})
    pooled = pd.concat(
        [
            data,
            data.assign(**{rs.LABEL: ALL_KINDS}),
            data.assign(**{rs.BENCHMARK: ALL_BENCHMARKS}),
            data.assign(**{rs.LABEL: ALL_KINDS, rs.BENCHMARK: ALL_BENCHMARKS}),
        ]
    )
    grouped = pooled.groupby([rs.BENCHMARK, rs.LABEL])[FROM_PROFILE_SHARE]
    rows = [
        *[name for name in benchmarks if name in set(data[rs.BENCHMARK])],
        ALL_BENCHMARKS,
    ]
    columns = [*[kind for kind in kinds if kind in set(data[rs.LABEL])], ALL_KINDS]
    shares = grouped.mean().unstack(rs.LABEL).reindex(index=rows, columns=columns)
    spans = (
        grouped.size()
        .unstack(rs.LABEL)
        .reindex(index=rows, columns=columns)
        .fillna(0)
        .astype(int)
    )
    return pd.concat({FROM_PROFILE_SHARE: shares, SPANS: spans}, axis=1)


def benchmark_kind_shares(
    frame: pd.DataFrame,
    *,
    benchmarks: Sequence[str],
    kinds: Sequence[str],
    reading: str = OWN,
    min_spans: int = MIN_CELL_SPANS,
    from_profile: Set[str] = FROM_PROFILE,
) -> pd.DataFrame:
    """The profile-value share alone, cells under `min_spans` replaced spans left NaN."""
    table = benchmark_kind_frame(
        frame,
        benchmarks=benchmarks,
        kinds=kinds,
        reading=reading,
        from_profile=from_profile,
    )
    return table[FROM_PROFILE_SHARE].where(table[SPANS] >= min_spans)


def provenance_validity(
    frame: pd.DataFrame, *, kinds: Sequence[str], from_profile: Set[str] = FROM_PROFILE
) -> pd.DataFrame:
    """Per kind: the valid share (`surrogate_outcomes`) of the surrogates that are the profile's value and of the rest.

    Only the kinds with a structural rule have a verdict; the rest of the rows are left out.
    """
    data = frame[[rs.LABEL, VALIDITY, OWN]].dropna(subset=[VALIDITY])
    data = data.assign(
        provenance=np.where(data[OWN].isin(from_profile), COPIED, NOT_COPIED)
    )
    data = pd.concat([data, data.assign(**{rs.LABEL: ALL_KINDS})])
    valid = data.assign(valid=data[VALIDITY].eq(so.VALID)).groupby(
        [rs.LABEL, "provenance"]
    )["valid"]
    table = pd.concat({"valid": valid.mean(), SPANS: valid.size()}, axis=1).unstack(
        "provenance"
    )
    table.columns = [
        f"{statistic}_{provenance}" for statistic, provenance in table.columns
    ]
    order = [*[kind for kind in kinds if kind in table.index], ALL_KINDS]
    columns = [
        f"{statistic}_{provenance}"
        for provenance in (COPIED, NOT_COPIED)
        for statistic in ("valid", SPANS)
    ]
    return table.reindex(index=order, columns=columns)


# --- Tables and figures -------------------------------------------------------------------------------------


def _percent(share: float) -> str:
    return NA_REP if pd.isna(share) else f"{100.0 * share:.1f}"


def conditioning_cells(
    own: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    name: Callable[[str], str],
    categories: Sequence[str] = CATEGORIES,
) -> pd.DataFrame:
    """String cells: the own-profile category shares, the replaced spans."""
    cells = pd.DataFrame(index=own.index)
    for category in categories:
        cells[CATEGORY_NAMES[category]] = own[category].map(_percent)
    cells["Replaced spans"] = own[SPANS].map(lambda n: f"{int(n):,d}")
    cells.index = pd.Index([name(key) for key in cells.index])
    return cells


def conditioning_latex(
    own: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    system: str,
    caption: str | None = None,
    label: str = "tab:radar-conditioning",
    style: TableStyle = PAPER_STYLE,
    categories: Sequence[str] = CATEGORIES,
) -> str:
    """The per-kind table as a `booktabs` float."""
    if caption is None:
        caption = (
            f"Share of {system}'s replaced spans that match the conditioning profile by category (\\%). "
            "Stored and derived forms are checked as written, then normalized; near copies have normalized edit distance at most 0.3."
        )
    return latex_table(
        conditioning_cells(own, summary, name=kind_name, categories=categories),
        caption=caption,
        label=label,
        index_names=["Kind"],
        style=style,
    )


def benchmark_latex(
    own: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    system: str,
    caption: str | None = None,
    label: str = "tab:radar-conditioning-benchmark",
    style: TableStyle = PAPER_STYLE,
    categories: Sequence[str] = CATEGORIES,
) -> str:
    """The same reading per benchmark as a `booktabs` float."""
    if caption is None:
        caption = (
            f"What {system} writes into the gold spans it replaced, per benchmark (\\% of the benchmark's replaced "
            "spans of the kinds the conditioning profile states a field for). Each benchmark annotates its own mix "
            "of kinds, so the columns are not directly comparable across rows."
        )
    return latex_table(
        conditioning_cells(own, summary, name=benchmark_name, categories=categories),
        caption=caption,
        label=label,
        index_names=["Benchmark"],
        style=style,
    )


def benchmark_kind_latex(
    shares: pd.DataFrame,
    *,
    system: str,
    caption: str | None = None,
    label: str = "tab:radar-conditioning-benchmark-kind",
    style: TableStyle = PAPER_STYLE,
    from_profile: Set[str] = FROM_PROFILE,
    merge_near_copies: bool = False,
) -> str:
    """Benchmark x kind profile-value shares as a `booktabs` float with a `diagbox` corner."""
    if caption is None:
        caption = (
            f"Share of {system}'s replaced spans that hold the conditioning profile's value "
            f"({from_profile_title(from_profile, merge_near_copies=merge_near_copies)}), per benchmark and kind; "
            f"a cell under {MIN_CELL_SPANS} replaced spans is left empty."
        )
    table = shares.rename(index=benchmark_name, columns=kind_name)
    return pivot_table_latex(
        table,
        caption=caption,
        label=label,
        corner=("Benchmark", "Kind"),
        index_names=["Benchmark"],
        style=style,
    )


def plot_conditioning_bars(
    tables: Mapping[str, pd.DataFrame],
    *,
    name: Callable[[str], str],
    pooled: str,
    categories: Sequence[str] = CATEGORIES,
    width_in: float = FIGURE_WIDTH_ICLR_IN,
) -> Figure:
    """One 100 % stacked bar per kind (or benchmark), the profile's own value at the bottom.

    The bars run from the most to the least profile values, the pooled bar last and set apart. `width_in` is the
    figure width; a notebook that draws its text larger than the paper's draws the figure wider by the same factor,
    so that LaTeX scales both back together.
    """
    figure, axes = plt.subplots(
        1,
        len(READINGS),
        figsize=(width_in, width_in / BARS_ASPECT),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, reading in zip(axes.flat, READINGS, strict=True):
        table = tables[reading]
        own_value = table[[c for c in categories if c in FROM_PROFILE or NEAR_COPY_MERGE.get(c) in FROM_PROFILE]]
        rest = own_value.drop(index=pooled, errors="ignore").sum(axis=1).sort_values(ascending=False, kind="stable")
        keys = [*rest.index, *([pooled] if pooled in table.index else [])]
        table = table.reindex(keys)
        positions = [i + (POOLED_GAP if key == pooled else 0.0) for i, key in enumerate(keys)]
        bottom = pd.Series(0.0, index=table.index)
        for category in categories:
            share = 100.0 * table[category].fillna(0.0)
            ax.bar(
                positions,
                share,
                width=BAR_WIDTH,
                bottom=bottom,
                color=CATEGORY_COLORS[category],
                label=CATEGORY_NAMES[category],
                **so.BAR_EDGE,
            )
            bottom = bottom + share
        so.style_share_axis(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(positions)
        # Anchored at the tick, so each slanted label ends under its own bar.
        ax.set_xticklabels(
            [name(key) for key in keys], rotation=BAR_LABEL_ROTATION, ha="right", rotation_mode="anchor"
        )
        for label, key in zip(ax.get_xticklabels(), keys, strict=True):
            if key == pooled:
                label.set_fontweight("bold")
        ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    axes.flat[0].set_ylabel("Replaced spans (%)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=LEGEND_COLUMNS,
        loc="outside upper center",
        frameon=False,
        handlelength=1.0,
        columnspacing=1.2,
    )
    return figure


def plot_benchmark_kind_heatmap(
    shares: pd.DataFrame,
    *,
    title: str,
    colorbar: str = "Exact + reformatted matches within the intended PII type (%)",
) -> Figure:
    """Benchmark x kind heatmap of the profile-value share; an empty cell had too few replaced spans."""
    width = HEATMAP_CELL_IN * shares.shape[1] + HEATMAP_PADDING_IN[0]
    height = HEATMAP_CELL_IN * shares.shape[0] + HEATMAP_PADDING_IN[1]
    figure, ax = plt.subplots(figsize=(width, height))
    seaborn.heatmap(
        100.0 * shares.rename(index=benchmark_name, columns=kind_name),
        annot=True,
        fmt=".0f",
        annot_kws={"fontsize": "x-small"},
        cmap=RATE_CMAP,
        vmin=0.0,
        vmax=100.0,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": colorbar},
        ax=ax,
    )
    ax.set_title(title, fontsize="small")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=so.TICK_ROTATION, ha="right")
    # No `set_layout_engine` here: the colorbar seaborn drew pins the engine the figure was created with
    # (`setup_matplotlib` asks for the constrained one), and matplotlib refuses to swap it afterwards.
    return figure


# --- Build and write ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Conditioning:
    """The categorized rows and, per kind and per benchmark, the tables of the own-profile reading, the summaries, the
    benchmark x kind shares, provenance x validity, the figures and the LaTeX floats."""

    frame: pd.DataFrame
    own: pd.DataFrame
    summary: pd.DataFrame
    benchmark_own: pd.DataFrame
    benchmark_summary: pd.DataFrame
    benchmark_kind: pd.DataFrame
    provenance: pd.DataFrame
    figure: Figure
    benchmark_figure: Figure
    heatmap: Figure
    latex: str
    benchmark_latex: str
    benchmark_kind_latex: str


def build(
    spans: pd.DataFrame,
    profiles: pd.DataFrame,
    *,
    scrubber: str,
    kinds: Sequence[str] = PROFILE_KINDS,
    benchmarks: Sequence[str] = EVAL_BENCHMARK_NAMES,
    name: str,
    seed: int = SEED,
    min_spans: int = MIN_CELL_SPANS,
    workers: int = 1,
    cache_dir: Path | None = None,
    from_profile: Set[str] = FROM_PROFILE,
    merge_near_copies: bool = False,
    figure_width_in: float = FIGURE_WIDTH_ICLR_IN,
) -> Conditioning:
    """The conditioning check of one profile-conditioned rewriter (`scrubber`) over its replaced spans of `kinds`.

    `figure_width_in` is the width of the two bar figures (`plot_conditioning_bars`).
    """
    frame = cached_conditioning_frame(
        spans[spans[rs.SCRUBBER] == scrubber],
        profiles[profiles[rs.SCRUBBER] == scrubber],
        kinds=kinds,
        seed=seed,
        workers=workers,
        cache_dir=cache_dir,
    )
    if frame.empty:
        raise ValueError(
            f"{scrubber} has no replaced span of {list(kinds)} in a document with a profile"
        )
    reported = merge_near_copy_labels(frame) if merge_near_copies else frame
    categories = MERGED_CATEGORIES if merge_near_copies else CATEGORIES
    own = share_table(reported, reading=OWN, kinds=kinds, categories=categories)
    summary = summary_table(
        reported, kinds=kinds, from_profile=from_profile, categories=categories
    )
    benchmark_own = benchmark_share_table(
        reported, reading=OWN, benchmarks=benchmarks, categories=categories
    )
    benchmark_summary = benchmark_summary_table(
        reported,
        benchmarks=benchmarks,
        from_profile=from_profile,
        categories=categories,
    )
    shares = benchmark_kind_shares(
        reported,
        benchmarks=benchmarks,
        kinds=kinds,
        reading=OWN,
        min_spans=min_spans,
        from_profile=from_profile,
    )
    return Conditioning(
        frame=frame,
        own=own,
        summary=summary,
        benchmark_own=benchmark_own,
        benchmark_summary=benchmark_summary,
        benchmark_kind=shares,
        provenance=provenance_validity(
            reported, kinds=kinds, from_profile=from_profile
        ),
        figure=plot_conditioning_bars(
            {OWN: own}, name=kind_name, pooled=ALL_KINDS, categories=categories, width_in=figure_width_in
        ),
        benchmark_figure=plot_conditioning_bars(
            {OWN: benchmark_own},
            name=benchmark_name,
            pooled=ALL_BENCHMARKS,
            categories=categories,
            width_in=figure_width_in,
        ),
        heatmap=plot_benchmark_kind_heatmap(
            shares,
            title=f"{name}: {from_profile_title(from_profile, merge_near_copies=merge_near_copies)}",
            colorbar=from_profile_colorbar(
                from_profile, merge_near_copies=merge_near_copies
            ),
        ),
        latex=conditioning_latex(own, summary, system=name, categories=categories),
        benchmark_latex=benchmark_latex(
            benchmark_own, benchmark_summary, system=name, categories=categories
        ),
        benchmark_kind_latex=benchmark_kind_latex(
            shares,
            system=name,
            from_profile=from_profile,
            merge_near_copies=merge_near_copies,
        ),
    )


def write(
    conditioning: Conditioning, out_dir: Path, *, stem: str = "radar_conditioning"
) -> list[Path]:
    """CSVs, the LaTeX floats and the figures under `out_dir`; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, frame in (
        ("span_matches", conditioning.frame),
        (OWN, conditioning.own),
        ("summary", conditioning.summary),
        (f"benchmark_{OWN}", conditioning.benchmark_own),
        ("benchmark_summary", conditioning.benchmark_summary),
        ("benchmark_kind", conditioning.benchmark_kind),
        ("provenance_validity", conditioning.provenance),
    ):
        path = out_dir / f"{stem}_{suffix}.csv"
        frame.to_csv(path)
        paths.append(path)
    for suffix, tex in (
        ("", conditioning.latex),
        ("_benchmark", conditioning.benchmark_latex),
        ("_benchmark_kind", conditioning.benchmark_kind_latex),
    ):
        path = out_dir / f"{stem}{suffix}.tex"
        path.write_text(tex + "\n", encoding="utf-8")
        paths.append(path)
    for suffix, figure in (
        ("bars", conditioning.figure),
        ("benchmark_bars", conditioning.benchmark_figure),
        ("benchmark_kind_heatmap", conditioning.heatmap),
    ):
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{stem}_{suffix}.{fmt}"
            figure.savefig(
                path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None
            )
            paths.append(path)
    return paths
