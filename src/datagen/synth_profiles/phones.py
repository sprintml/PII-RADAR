"""Phone numbers that `phonenumbers` itself certifies as valid.

A prefix (the national number minus its last four digits) is admitted to the prepare-time table only
when every one of its 10,000 completions validates. Runtime decodes a permuted index into
`(prefix, tail)` with no validation: valid because the prefix was proved total, unique because the
decode is injective.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Iterator, Sequence
from itertools import zip_longest

import phonenumbers
from phonenumbers import PhoneNumberFormat, PhoneNumberType

from ..common.value_patterns import MAX_PHONE_DIGITS, MIN_PHONE_DIGITS
from .rng import feistel, feistel_key, generator_for

TAIL_DIGITS = 4
TAIL_SPACE = 10**TAIL_DIGITS

# VOIP and premium-rate lines would make a population of people look wrong.
CANDIDATE_TYPES = (PhoneNumberType.MOBILE, PhoneNumberType.FIXED_LINE, PhoneNumberType.FIXED_LINE_OR_MOBILE)

# How many random national numbers to try per region while hunting for prefixes.
PREFIX_SEARCH_ATTEMPTS = 4000
# Capacity per region is `MAX_PREFIXES_PER_REGION * TAIL_SPACE`, 640,000 numbers.
MAX_PREFIXES_PER_REGION = 64


def _national_lengths(region: str) -> tuple[int, ...]:
    """National-number lengths the region's example numbers use, longest first."""
    lengths = []
    for number_type in CANDIDATE_TYPES:
        example = phonenumbers.example_number_for_type(region, number_type)
        if example is not None:
            # `national_significant_number` keeps Italy's significant leading zero; the integer form drops it.
            lengths.append(len(phonenumbers.national_significant_number(example)))
    return tuple(sorted(set(lengths), reverse=True))


def _parse_national(region: str, national: str) -> phonenumbers.PhoneNumber | None:
    """`national` parsed for `region` if it round-trips as the significant national number, else None."""
    try:
        parsed = phonenumbers.parse(national, region)
    except phonenumbers.NumberParseException:
        return None
    return parsed if phonenumbers.national_significant_number(parsed) == national else None


def _is_line(parsed: phonenumbers.PhoneNumber) -> bool:
    """Valid and of a type a person holds; an UNKNOWN type passes `is_valid_number` in a few regions."""
    return phonenumbers.is_valid_number(parsed) and phonenumbers.number_type(parsed) in CANDIDATE_TYPES


def _is_owned_line(region: str, national: str) -> bool:
    """Whether `national` round-trips as the significant national number, is a typed line, and is attributed
    to this region rather than to a parent plan's owner."""
    parsed = _parse_national(region, national)
    return parsed is not None and _is_line(parsed) and phonenumbers.region_code_for_number(parsed) == region


def candidate_prefixes(
    region: str, *, seed: object = 0, attempts: int = PREFIX_SEARCH_ATTEMPTS, limit: int = MAX_PREFIXES_PER_REGION
) -> tuple[str, ...]:
    """Prefixes worth verifying, discovered by sampling the region's national-number space.

    Every national length is sampled and the hits are interleaved across lengths, so a plan whose
    mobile and fixed lines differ in length (Brazil, Japan) yields a table of both types rather than
    only the longest.
    """
    rng = generator_for("phone-prefix", seed, region)
    found_by_length: list[dict[str, None]] = []
    for length in _national_lengths(region):
        if length <= TAIL_DIGITS:
            continue
        head = length - TAIL_DIGITS
        found: dict[str, None] = {}
        for _ in range(attempts):
            # Leading zeros are not filtered here: Italy's is significant, and elsewhere the round-trip rejects them.
            national = "".join(str(d) for d in rng.integers(0, 10, size=length))
            # On a shared plan (NANP, +7) a random national is usually valid as the parent's number, so
            # ownership is checked here or the Dominican Republic never sees its own 809 prefixes.
            if _is_owned_line(region, national):
                found.setdefault(national[:head], None)
                if len(found) >= limit * 2:
                    break
        if found:
            found_by_length.append(found)
    interleaved: dict[str, None] = {}
    for group in zip_longest(*found_by_length):
        for prefix in group:
            if prefix is not None:
                interleaved.setdefault(prefix, None)
    return tuple(interleaved)


def prefix_is_total(region: str, prefix: str) -> bool:
    """Whether every one of the prefix's 10,000 completions is a line of `region`, which lets runtime skip validation.

    Ownership is part of the test because territories on a shared calling code are allotted blocks
    narrower than a prefix: Cocos (Keeling) Islands owns +61 8 5106 0xxx while the rest of 8 5106
    xxxx is Australia, so a prefix whose tail 0000 is the territory's is not thereby all its own.
    """
    return all(_is_owned_line(region, f"{prefix}{tail:04d}") for tail in range(TAIL_SPACE))


def build_prefix_table(
    region: str, *, seed: object = 0, limit: int = MAX_PREFIXES_PER_REGION, attempts: int = PREFIX_SEARCH_ATTEMPTS
) -> tuple[str, ...]:
    """The verified prefix table for one region; prepare-time only.

    Only prefixes the region owns are kept: a territory on a parent's plan gets an empty table and is
    excluded rather than shipped `region_incoherent`. A territory with a single area code needs far
    more `attempts` than a country, since only one random national in a thousand is its own.
    """
    owned: list[str] = []
    for prefix in candidate_prefixes(region, seed=seed, attempts=attempts, limit=limit):
        if not prefix_is_total(region, prefix):
            continue
        owned.append(prefix)
        if len(owned) >= limit:
            break
    return tuple(sorted(owned))


def _prefix_table_job(args: tuple[str, object, int, int]) -> tuple[str, list[str]]:
    region, seed, limit, attempts = args
    return region, list(build_prefix_table(region, seed=seed, limit=limit, attempts=attempts))


def build_prefix_tables(
    regions: Sequence[str],
    *,
    seed: object = 0,
    limit: int = MAX_PREFIXES_PER_REGION,
    attempts: int = PREFIX_SEARCH_ATTEMPTS,
    processes: int,
) -> list[tuple[str, list[str]]]:
    """`build_prefix_table` for every region, in order, on a pool of `processes`; a region may come back empty."""
    with mp.Pool(processes) as pool:
        return pool.map(_prefix_table_job, [(region, seed, limit, attempts) for region in regions])


def capacity(prefixes: Sequence[str]) -> int:
    """How many distinct numbers a prefix table can issue."""
    return len(prefixes) * TAIL_SPACE


def canonical_line_number(text: str, region: str) -> str | None:
    """The E.164 form of a spelled number that is a valid line of `region`, or None.

    Unlike `_is_owned_line`, which judges a bare national number at prepare time, this accepts any spelling
    (`86(434)869-8388`, `+7 914 265 9260`) and applies the same three conditions the generator
    guarantees: valid, attributed to the region itself, and a mobile or fixed line.
    """
    try:
        parsed = phonenumbers.parse(text, region)
    except phonenumbers.NumberParseException:
        return None
    if not _is_line(parsed) or phonenumbers.region_code_for_number(parsed) != region:
        return None
    return phonenumbers.format_number(parsed, PhoneNumberFormat.E164)


def phone_for(
    region: str, index: int, prefixes: Sequence[str], *, seed: object = 0, key_parts: Sequence[object] = ()
) -> str:
    """The `index`-th E.164 number of a region, unique in `index`, permuted so records never walk one exchange.

    `key_parts` salts the permutation so a second set drawn from the same tables (the Mockaroo
    enrichment) never reissues the synth build's numbers.
    """
    space = capacity(prefixes)
    if not space:
        raise ValueError(f"no verified phone prefixes for {region}")
    if not 0 <= index < space:
        raise ValueError(f"phone index {index} exceeds {region} capacity {space}")
    permuted = feistel(index, feistel_key(seed, region, "phone", *key_parts), space)
    prefix = prefixes[permuted // TAIL_SPACE]
    national = f"{prefix}{permuted % TAIL_SPACE:04d}"
    parsed = phonenumbers.parse(national, region)
    return phonenumbers.format_number(parsed, PhoneNumberFormat.E164)


def _round_trips(text: str, e164: str, region: str) -> bool:
    """Whether a spelling parses back to the same valid number, which is what makes it safe to ship."""
    digits = sum(char.isdigit() for char in text)
    if not MIN_PHONE_DIGITS <= digits <= MAX_PHONE_DIGITS:
        return False
    try:
        parsed = phonenumbers.parse(text, region)
    except phonenumbers.NumberParseException:
        return False
    return phonenumbers.is_valid_number(parsed) and phonenumbers.format_number(parsed, PhoneNumberFormat.E164) == e164


def _bracket_group(spaced: str, position: int) -> str | None:
    """Bracket one space-separated group: `+48 22 123 45 67` -> `+48 (22) 123 45 67`, `030 12345678` -> `(030) 12345678`."""
    parts = spaced.split(" ")
    if len(parts) < 3 or "(" in spaced:
        return None
    return " ".join(f"({part})" if i == position else part for i, part in enumerate(parts))


def format_variants(e164: str, region: str) -> Iterator[str]:
    """Every distinct spelling of one number that parses back to it, canonical first.

    Built from `phonenumbers`' own international and national groupings with the separators and
    dialling prefixes people actually type: dashes, dots, no separators, bracketed area codes, the
    `00` international prefix, the `+CC (0)` trunk form and the `tel:` URI. Anything that fails
    to round-trip for the region (or has fewer than `MIN_PHONE_DIGITS` digits) is dropped.
    """
    parsed = phonenumbers.parse(e164, region)
    canonical = phonenumbers.format_number(parsed, PhoneNumberFormat.E164)
    international = phonenumbers.format_number(parsed, PhoneNumberFormat.INTERNATIONAL)
    national = phonenumbers.format_number(parsed, PhoneNumberFormat.NATIONAL)
    country_code = f"+{parsed.country_code}"
    rest = international[len(country_code) :].strip()
    national_significant = phonenumbers.national_significant_number(parsed)
    trunk_form = national if national.replace(" ", "").replace("-", "") != national_significant else None
    candidates: list[str | None] = [
        canonical,
        international,
        national,
        international.replace(" ", "-"),
        international.replace(" ", ".").replace("-", "."),
        national.replace(" ", "-") if "(" not in national else None,
        national.replace(" ", ".") if "(" not in national else None,
        national.replace(" ", ""),
        _bracket_group(international, 1),
        _bracket_group(national, 0),
        f"00{parsed.country_code} {rest}",
        f"00{canonical[1:]}",
        f"{country_code} (0){trunk_form[1:]}" if trunk_form and trunk_form.startswith("0") else None,
        f"{country_code} {rest.replace(' ', '')}",
        f"{country_code}-{rest.replace(' ', '-')}",
        phonenumbers.format_number(parsed, PhoneNumberFormat.RFC3966),
    ]
    seen: set[str] = set()
    for text in candidates:
        if text is None or text in seen:
            continue
        seen.add(text)
        if text == canonical or _round_trips(text, canonical, region):
            yield text
