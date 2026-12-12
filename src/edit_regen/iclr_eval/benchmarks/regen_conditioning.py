# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Final
import pandas as pd
import phonenumbers
from rapidfuzz.distance import Levenshtein
from ..blind_mia.regen_slots import trim_candidate
from . import replaced_spans as rs
from . import structural_checks as sc
from . import surrogate_outcomes as so
from .shapes import DIGIT_RE, email_underneath
FIELDS_BY_KIND: Mapping[str, tuple[str, ...]] = MappingProxyType({'PERSON_NAME': ('given_name', 'last_name'), 'USERNAME': ('email',), 'EMAIL': ('email',), 'PHONE': ('phone_number',), 'ADDRESS': ('address',), 'STREET': ('address',), 'CITY': ('city',), 'ZIPCODE': ('postcode',), 'COUNTRY': ('country',), 'DOB': ('date_of_birth',), 'AGE': ('age',), 'SEX': ('sex',), 'GENDER': ('sex',), 'CREDIT_CARD': ('credit_card_number',), 'CVV': ('cvv',), 'SSN': ('national_id', 'tax_id'), 'NATIONAL_ID': ('national_id',), 'TAX_ID': ('tax_id',), 'PASSPORT': ('passport',), 'DRIVER_LICENSE': ('driver_license',), 'IPV4': ('ip_address',), 'IPV6': ('ip_address',)})
EXCLUDED_KINDS: Final = frozenset({'ADDRESS'})
PROFILE_KINDS: Final = tuple((kind for kind in FIELDS_BY_KIND if kind not in EXCLUDED_KINDS))
SWEEP_FIELDS_BY_KIND: Mapping[str, tuple[str, ...]] = MappingProxyType({**FIELDS_BY_KIND, 'STATE': ('state',), 'CARD_EXPIRY': ('card_expiry',)})
EXACT: Final = 'exact'
REFORMATTED: Final = 'reformatted'
OTHER_FIELD: Final = 'other_field'
NEAR_COPY: Final = 'near_copy'
OTHER_FIELD_NEAR_COPY: Final = 'other_field_near_copy'
UNRELATED: Final = 'unrelated'
NEAR_COPY_MERGE: Mapping[str, str] = MappingProxyType({NEAR_COPY: REFORMATTED, OTHER_FIELD_NEAR_COPY: OTHER_FIELD})
NEAR_COPY_DISTANCE: Final = 0.3
NEAR_COPY_KINDS: Final = frozenset(SWEEP_FIELDS_BY_KIND) - {'DOB', 'CARD_EXPIRY'}
MIN_NEAR_COPY_CHARS: Final = 4
MIN_OTHER_FIELD_CHARS: Final = 4

def merge_category(category: str) -> str:
    """Fold a near-copy class into the profile-value or other-field class it belongs to."""
    return NEAR_COPY_MERGE.get(category, category)
_ALNUM_RE = re.compile('[^\\W_]+', re.UNICODE)
_NUMBER_RE = re.compile('\\d[\\w/-]*')
_NUMBER_FIRST_RE = re.compile('(?P<number>\\d[\\w/-]*)\\s+(?P<street>\\D.*?)')
_NUMBER_LAST_RE = re.compile('(?P<street>.*?\\D)[\\s,]+(?P<number>\\d[\\w/-]*)')
IP_KINDS: Final = frozenset({'IPV4', 'IPV6'})

def _alnum(value: str) -> str:
    return ''.join(_ALNUM_RE.findall(value)).casefold()

def _digits(value: str) -> str:
    return ''.join(DIGIT_RE.findall(value))

def _full_names(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The profile's name written as a benchmark may annotate it, given the profile states the parts separately."""
    given, last = (profile.get('given_name', ''), profile.get('last_name', ''))
    if not (given and last):
        return ()
    return (f'{given} {last}', f'{last} {given}', f'{last}, {given}')

def address_parts(address: str) -> tuple[str, str]:
    """The street and the house number of a profile address; the number is empty if the address states none.

    The profiles write an address one of two ways: the whole postal address, `street, number, postcode, city,
    country`, or just `number street` (`08626 Mosinee Hill`) where the profile states the postcode separately.
    """
    parts = [part.strip() for part in address.split(',')]
    if len(parts) >= 3 and _NUMBER_RE.fullmatch(parts[1]):
        return (parts[0], parts[1])
    for pattern in (_NUMBER_FIRST_RE, _NUMBER_LAST_RE):
        match = pattern.fullmatch(address.strip())
        if match is not None:
            return (match['street'].strip(), match['number'])
    return (address.strip(), '')

def _address_forms(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The street with its house number written the ways a benchmark writes one, the street alone, and -- for a
    profile whose address is only a street and a number -- the postal address its other fields complete.

    A benchmark that annotates the house number and the street (Nemotron-PII, SPY) can only be read against the head
    of a full postal address; one that annotates the whole of it (Privasis-Zero, REDACT) against the field itself;
    one that annotates the street alone (pii-masking-300k) against the street.
    """
    address = profile.get('address', '')
    if not address:
        return ()
    street, number = address_parts(address)
    forms = [street]
    if number:
        forms += [f'{street}, {number}', f'{street} {number}', f'{number} {street}']
    city, postcode = (profile.get('city', ''), profile.get('postcode', ''))
    if city and city not in address:
        forms.append(f'{address}, {city}')
        if postcode and postcode not in address:
            forms += [f'{address}, {postcode} {city}', f'{address}, {city} {postcode}']
    return tuple(dict.fromkeys((form for form in forms if form and form != address)))

def _email_local_part(profile: Mapping[str, str]) -> tuple[str, ...]:
    """The local part of the profile's e-mail, the only username the profile offers (the address de-obfuscated
    first, since a profile may spell it `name[at]host`)."""
    email = profile.get('email', '')
    local = email_underneath(email).split('@', 1)[0] if email else ''
    return (local,) if local and local != email else ()
DERIVED_BY_KIND: Mapping[str, DerivedValues] = MappingProxyType({'PERSON_NAME': _full_names, 'USERNAME': _email_local_part, 'ADDRESS': _address_forms, 'STREET': _address_forms})

@lru_cache(maxsize=65536)
def canonical(value: str, kind: str, region: str | None=None) -> str:
    """The spelling-free form of a value of `kind`; `region` is the country a national-format phone number is read in."""
    text = trim_candidate(value)
    if kind == 'EMAIL':
        return email_underneath(text).casefold()
    if kind == 'PHONE':
        try:
            number = phonenumbers.parse(sc.with_area_code_parenthesis(text), region or sc.NANP_REGION)
        except phonenumbers.NumberParseException:
            return _digits(text)
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
    if kind == 'CREDIT_CARD':
        return _digits(text)
    if kind == 'CARD_EXPIRY':
        match = re.fullmatch('(\\d{1,2})\\s*[/.-]\\s*(\\d{2}|\\d{4})', text)
        if match is not None:
            month, year = map(int, match.groups())
            if 1 <= month <= 12:
                return f'{(year + 2000 if year < 100 else year):04d}-{month:02d}'
        match = re.fullmatch('(\\d{4})\\s*[/.-]\\s*(\\d{1,2})', text)
        if match is not None:
            year, month = map(int, match.groups())
            if 1 <= month <= 12:
                return f'{year:04d}-{month:02d}'
        return _alnum(text)
    if kind == 'DOB':
        day = sc.calendar_day(text)
        return day.isoformat() if day is not None else text.casefold()
    if kind in IP_KINDS:
        try:
            return ipaddress.ip_address(text.split('%', 1)[0]).compressed
        except ValueError:
            return text.casefold()
    return _alnum(text)

def _same_value(
    surrogate: str, expected: str, kind: str, region: str | None, language: str | None
) -> bool:
    if kind == "DOB":
        # ReGen often writes the profile's date in another language than the document's (`22. Julio 1959` in a German
        # document), which the document's language alone cannot parse; `canonical` reads a date without a language too.
        days = sc.calendar_days(surrogate, language) | sc.calendar_days(surrogate)
        return bool(days & sc.calendar_days(expected))
    return canonical(surrogate, kind, region) == canonical(expected, kind, region)

def expected_values(kind: str, profiles: Sequence[Mapping[str, str]]) -> list[tuple[str, str | None]]:
    """Every value of `kind` the document's profiles offer -- the fields and the derived forms -- with its region."""
    values: list[tuple[str, str | None]] = []
    derive = DERIVED_BY_KIND.get(kind)
    for profile in profiles:
        region = profile.get(rs.PROFILE_REGION_FIELD)
        values += [(value, region) for field in SWEEP_FIELDS_BY_KIND[kind] if (value := profile.get(field))]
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

def _profile_key(profiles: Sequence[Mapping[str, str]]) -> ProfileKey:
    return tuple((tuple(sorted(profile.items())) for profile in profiles))

@lru_cache(maxsize=4096)
def _expected_values(key: ProfileKey, kind: str) -> tuple[tuple[str, str | None], ...]:
    return tuple(dict.fromkeys(expected_values(kind, [dict(profile) for profile in key])))

@lru_cache(maxsize=4096)
def _candidates(key: ProfileKey, kind: str) -> tuple[ProfileCandidate, ...]:
    """Compile each document/kind once; bounded caches also support a full benchmark run."""
    return tuple((ProfileCandidate(kind, value, region, canonical(value, kind, region), _digits(value) if kind == 'PHONE' else '') for value, region in _expected_values(key, kind)))

@lru_cache(maxsize=1024)
def _other_candidates(key: ProfileKey, kind: str) -> tuple[ProfileCandidate, ...]:
    own_fields = set(FIELDS_BY_KIND[kind])
    candidates = []
    seen = set()
    normalization_families = {'PHONE': 'PHONE', 'DOB': 'DOB', 'EMAIL': 'EMAIL', 'IPV4': 'IP', 'IPV6': 'IP', 'CREDIT_CARD': 'CREDIT_CARD', 'CARD_EXPIRY': 'CARD_EXPIRY'}
    remaining = tuple((tuple(((field, value) for field, value in profile if field not in own_fields)) for profile in key))
    for other_kind, fields in SWEEP_FIELDS_BY_KIND.items():
        if not set(fields) - own_fields:
            continue
        candidate_key = remaining if own_fields.intersection(fields) else key
        for candidate in _candidates(candidate_key, other_kind):
            signature = (candidate.value, candidate.region, candidate.normalized, normalization_families.get(other_kind, 'ALNUM'))
            if signature not in seen:
                seen.add(signature)
                candidates.append(candidate)
    return tuple(candidates)

def _could_be_date(text: str) -> bool:
    """Cross-type date parsing requires numeric day/year components (or an eight-digit compact date).

    This avoids multilingual dateparser searches for names, e-mails and identifiers. Written-out-number
    dates are outside the fallback's format support; own-type DOB matching retains the existing parser.
    """
    numbers = re.findall('\\d+', text)
    if '@' in text:
        return False
    if len(numbers) == 1:
        return len(numbers[0]) == 8
    return 2 <= len(numbers) <= 3 and all((len(number) <= 4 for number in numbers)) or bool(re.match('^\\d{4}-\\d{1,2}-\\d{1,2}[T ]\\d{1,2}:', text))

def _distances(text: str, candidates: Sequence[ProfileCandidate], language: str | None, *, cross_type: bool=False):
    """Normalize the surrogate once per distinct type/region, then use RapidFuzz's native distance."""
    normalized = {}
    digits = None
    days = None
    for candidate in candidates:
        if cross_type and candidate.kind == 'DOB' and (not _could_be_date(text)):
            yield (Levenshtein.normalized_distance(text.casefold(), candidate.normalized), candidate)
            continue
        key = (candidate.kind, candidate.region)
        if key not in normalized:
            normalized[key] = canonical(text, *key)
        distance = Levenshtein.normalized_distance(normalized[key], candidate.normalized)
        if candidate.kind == 'PHONE':
            if digits is None:
                digits = _digits(text)
            distance = min(distance, Levenshtein.normalized_distance(digits, candidate.digits))
        elif candidate.kind == 'DOB':
            if days is None:
                days = sc.calendar_days(text, language)
            if days & sc.calendar_days(candidate.value):
                distance = 0.0
        yield (distance, candidate)

@lru_cache(maxsize=8192)
def _match_profile(text: str, kind: str, key: ProfileKey, language: str | None) -> ProfileMatch:
    if any((text == value for value, _ in _expected_values(key, kind))):
        return ProfileMatch(EXACT, 0.0)
    values = _candidates(key, kind)
    distances = list(_distances(text, values, language))
    own_distance = min((distance for distance, _ in distances), default=None)
    if any((_same_value(text, candidate.value, kind, candidate.region, language) for candidate in values)):
        return ProfileMatch(REFORMATTED, 0.0)
    if kind in NEAR_COPY_KINDS and any((distance <= NEAR_COPY_DISTANCE and len(candidate.normalized) >= MIN_NEAR_COPY_CHARS for distance, candidate in distances)):
        return ProfileMatch(NEAR_COPY, own_distance)
    others = list(_distances(text, _other_candidates(key, kind), language, cross_type=True))
    if not others:
        return ProfileMatch(UNRELATED, own_distance)
    distance, closest = min(others, key=lambda item: item[0])
    category = UNRELATED
    long_enough = len(_alnum(text)) >= MIN_OTHER_FIELD_CHARS
    eligible = [(d, c) for d, c in others if long_enough and len(_alnum(c.value)) >= MIN_OTHER_FIELD_CHARS]
    equal = [(d, c) for d, c in eligible if text == c.value or ((c.kind != 'DOB' or _could_be_date(text)) and _same_value(text, c.value, c.kind, c.region, language))]
    near = [(d, c) for d, c in eligible if c.kind in NEAR_COPY_KINDS and len(c.normalized) >= MIN_NEAR_COPY_CHARS and (d <= NEAR_COPY_DISTANCE)]
    if equal:
        category = OTHER_FIELD
        distance, closest = min(equal, key=lambda item: item[0])
    elif near:
        category = OTHER_FIELD_NEAR_COPY
        distance, closest = min(near, key=lambda item: item[0])
    return ProfileMatch(category, own_distance, distance, closest.kind, closest.value)

def match_profile(surrogate: str, kind: str, profiles: Sequence[Mapping[str, str]], *, language: str | None=None) -> ProfileMatch:
    """Try the intended type first, then sweep other PII fields of the same document's profiles.

    The fallback uses each candidate's type for normalization. Its nearest distance is reported even when
    above the threshold; missing distances mean that no candidate was available or the sweep was skipped.
    """
    return _match_profile(trim_candidate(surrogate), kind, _profile_key(profiles), language)


# --- Conditioning share and summary tables -------------------------------------------------------------
# Copied verbatim from pii_masker refactor-common (working tree read 2026-12-12),
# src/benchmarks/regen_conditioning.py: constants at lines 127-128, 138-147, 152, 189, 192-193, 196, 203;
# `from_profile_categories` 211, `merge_near_copy_labels` 224, `profile_values` / `has_field` 684-696,
# `_share_table` / `share_table` 932-972, `_summary_table` / `summary_table` 993-1037 (`NEAR_COPY_MERGE` and
# `merge_category` were already ported above). `build` (line 1371) applies them to one scrubber's span
# matches: with `merge_near_copies=True`, as both shape notebooks call it, the rows are folded by
# `merge_near_copy_labels` and tabulated over `MERGED_CATEGORIES`. The per-benchmark tables, figures and LaTeX
# are not ported.
ALL_KINDS: Final = so.ALL_KINDS
ALL_KINDS_NAME: Final = "All kinds"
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
MERGED_CATEGORIES: Final = (EXACT, REFORMATTED, OTHER_FIELD, UNRELATED)

OWN: Final = "own"
SPANS: Final = "n"
NO_FIELD: Final = "no_field"
EXPECTED_SEPARATOR: Final = " | "
FROM_PROFILE_SHARE: Final = "from_profile"


def from_profile_categories(from_profile: Set[str]) -> tuple[str, ...]:
    """`CATEGORIES` that count as from the profile, in bar order."""
    unknown = set(from_profile) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown from-profile categories: {sorted(unknown)}")
    return tuple(category for category in CATEGORIES if category in from_profile)


def merge_near_copy_labels(frame: pd.DataFrame, *, reading: str = OWN) -> pd.DataFrame:
    """The frame with near-copy labels folded: own-type into reformatted, other-field into another field."""
    return frame.assign(**{reading: frame[reading].map(merge_category)})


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

