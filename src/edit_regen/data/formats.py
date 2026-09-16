"""Value formats: the run-length template of a value, and transferring one.

Two jobs live here, and they share one primitive.

:func:`value_template` reduces a value to a run-length character-class
skeleton (``4895-3700-3279-2142`` -> ``D4-D4-D4-D4``). It was written for the
mined format inventories the profile-reconstruction evaluation scores against,
and :mod:`src.edit_regen.evaluation.profile_reconstruction.formats` still
re-exports it, but it is a property of a value rather than of an evaluation,
and the cache builder needs it too.

:func:`transfer_format` is what the builder needs it for. The template build
pairs a document with two unrelated profiles: the source profile's values are
written into the document, the target profile's values are what the model has
to produce. Drawn independently, the target's *format* is the target row's --
a Brazilian ``07/06/1957`` becomes a mockaroo ``6/7/1957`` and a spaced card
becomes a bare digit run -- so the edit the model learns is "replace this value
with a value in some other format", and nothing in the training data ever says
"keep the document's conventions". Transferring the format writes the target's
*content* in the source's *shape* wherever the two are compatible, which is
what makes reformatting supervised at all.

Only formats are moved, never content: a transfer either re-lays the target's
own characters (:func:`refill_runs`) or re-renders the target's own date
(:func:`render_date`). A transfer that cannot be done exactly is not done: the
caller keeps the target's format and counts the fallback.

Nothing here is used at inference. The head reads the document and writes the
replacement itself; these rules only decide what its training targets look
like.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

MAXIMUM_TEMPLATED_LENGTH = 128
LONG_VALUE_TEMPLATE = "LONG"
EMPTY_VALUE_TEMPLATE = ""

_LENGTHLESS_CLASSES = frozenset("AaL")


def value_template(value: str, *, relaxed: bool = False) -> str:
    """Reduce one value to a run-length character-class skeleton.

    ``4895-3700-3279-2142`` becomes ``D4-D4-D4-D4``: digit and literal runs
    keep their exact length because it is usually the diagnostic part of a
    fixed-width identifier (a group size, a checksum digit, a fixed-length
    code).  Letter runs (``A``/``a``/``L``) drop their length instead and
    template as the bare class, e.g. ``RWA-7X9Q2L5`` becomes ``A-DADADAD``:
    free-text words and names -- an email local part, a domain label, a
    person's name embedded in a document number -- take on essentially every
    length, so counting them turns one format into a combinatorial explosion
    of near-duplicate templates and starves the long tail (this is why an
    email's mined-inventory coverage of its *own* validation split used to
    sit near 60% instead of near 100%: `ten_m_ours_1m.json` alone held 49k
    distinct email templates, 20k of them seen exactly once in ~1M rows).
    Punctuation is kept verbatim, so a template still shows the separators a
    reader recognises the field by.  Because literals are never alphanumeric,
    a class symbol can never be confused with a literal character.

    ``relaxed`` merges digits and letters into one ``X`` class, which keeps
    its length: hex-valued fields need it exact, since under the strict rule
    a MAC address takes dozens of templates purely from which nibbles
    happened to land on digits, while relaxed gives every MAC the same
    ``X2:X2:X2:X2:X2:X2``.
    """
    if len(value) > MAXIMUM_TEMPLATED_LENGTH:
        return LONG_VALUE_TEMPLATE
    pieces: list[str] = []
    current: str | None = None
    run = 0

    def flush() -> None:
        nonlocal current, run
        if current is not None:
            if current in _LENGTHLESS_CLASSES:
                pieces.append(current)
            else:
                pieces.append(current if run == 1 else f"{current}{run}")
        current = None
        run = 0

    for character in value:
        if character.isspace():
            symbol = " "
        elif relaxed and character.isalnum():
            symbol = "X"
        elif character.isdigit():
            symbol = "D"
        elif character.isalpha():
            if not character.isascii():
                symbol = "L"
            else:
                symbol = "A" if character.isupper() else "a"
        else:
            symbol = character
        if symbol == current:
            run += 1
            continue
        flush()
        current = symbol
        run = 1
    flush()
    return "".join(pieces)


# --------------------------------------------------------------------------
# Where a value came from
# --------------------------------------------------------------------------

# The fields whose format the build transfers from the source value to the
# target value. Every one is an identifier written in a fixed shape a reader
# recognises the field by; `name`, `city`, `country`, `email` and `address`
# are deliberately absent, because their shape *is* their content.
FORMAT_TRANSFER_FIELDS: tuple[str, ...] = (
    "date_of_birth",
    "phone_number",
    "credit_card_number",
    "national_id",
    "tax_id",
    "passport",
    "driver_license",
    "postcode",
)


@dataclass(frozen=True)
class ValueOrigin:
    """Which pool subset and region a value was drawn from.

    Only dates need it: the same ``D2/D2/D4`` skeleton is day-first in one
    subset and month-first in another, and nothing in the value itself says
    which (``07/06/1957`` is a valid date read either way).
    """

    subset: str = ""
    region: str = ""


def value_origin(identity: str, profile: Mapping[str, Any]) -> ValueOrigin:
    """The origin of the values of one drawn profile.

    ``identity`` is the pool's ``<subset>:<id>``; the region is the profile's
    own column.
    """
    subset = str(identity).split(":", 1)[0]
    return ValueOrigin(subset, str(profile.get("region") or "").upper())


# --------------------------------------------------------------------------
# Refilling one value's shape with another value's characters
# --------------------------------------------------------------------------

_DIGIT_CLASS = "D"
_LETTER_CLASS = "A"


def character_classes(value: str) -> str:
    """The alphanumeric stream of a value as ``D`` (digit) and ``A`` (letter).

    Punctuation, spacing and case are dropped: they are what a refill
    *rewrites*, so they must not decide whether two values are compatible.
    """
    return "".join(
        _DIGIT_CLASS if character.isdigit() else _LETTER_CLASS
        for character in value
        if character.isalnum()
    )


def refill_runs(source_value: str, target_value: str) -> str | None:
    """Write the target's characters into the source's shape, or ``None``.

    The two values are compatible when their alphanumeric streams agree
    position by position on digit-versus-letter (:func:`character_classes`);
    then the source's separators, spacing and letter case are kept and only
    its alphanumeric characters are replaced, in order, by the target's.
    ``4895-3700-3279-2142`` and ``5105105105105100`` give
    ``5105-1051-0510-5100``. Streams of different lengths, or disagreeing on a
    position, give ``None``: shortening or padding a value would invent
    content, which this must never do.
    """
    if not source_value or not target_value:
        return None
    if character_classes(source_value) != character_classes(target_value):
        return None
    stream = iter(character for character in target_value if character.isalnum())
    pieces: list[str] = []
    for character in source_value:
        if not character.isalnum():
            pieces.append(character)
            continue
        replacement = next(stream)
        if character.isalpha() and replacement.isalpha():
            replacement = replacement.upper() if character.isupper() else replacement.lower()
        pieces.append(replacement)
    return "".join(pieces)


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------

MONTH_NAMES: tuple[str, ...] = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
MONTH_ABBREVIATIONS: tuple[str, ...] = tuple(name[:3] for name in MONTH_NAMES)

# The orders a numeric date template can be read in, per separator, as mined
# from the pool (see the module docstring of `profiles.synthesis` for how the
# generated subset writes them):
#
# * `D2-D2-D4` and `D2.D2.D4` are day-first throughout the pool;
# * `D4-D2-D2` and `D4/D2/D2` are ISO, year first;
# * `D2/D2/D4` is the ambiguous one, and is resolved by subset and region
#   (`SLASHED_DATE_ORDERS`, `DAY_FIRST_ANGLOPHONE_REGIONS`).
DATE_ORDERS: dict[str, tuple[str, ...]] = {
    "D2-D2-D4": ("DMY",),
    "D2.D2.D4": ("DMY",),
    "D4-D2-D2": ("YMD",),
    "D4/D2/D2": ("YMD",),
}
# `profiles` writes `D2/D2/D4` both ways and states no convention, so both are
# tried, month-first first (the majority of the rows that disambiguate);
# `mockaroo_profiles` is month-first only.
SLASHED_DATE_ORDERS: dict[str, tuple[str, ...]] = {
    "profiles": ("MDY", "DMY"),
    "mockaroo_profiles": ("MDY",),
}
# The generated anglophone subset renders a numeric date day-first for these
# regions and month-first for the rest (`profiles.synthesis.ANGLOPHONE_LOCALES`).
DAY_FIRST_ANGLOPHONE_REGIONS = frozenset({"GB", "AU", "IE"})
ANGLOPHONE_SUBSET_NAME = "anglophone_profiles"
# A month-name date, keyed by its template with every letter-class run
# collapsed to `W`: `17 May 1992` is `D2 W D4`, `May 17, 1992` is `W D, D4`.
MONTH_NAME_TEMPLATES: dict[str, tuple[str, ...]] = {
    "D2 W D4": ("DMY",),
    "D W D4": ("DMY",),
    "D2-W-D4": ("DMY",),
    "D-W-D4": ("DMY",),
    "W D, D4": ("MDY",),
    "W D2, D4": ("MDY",),
    "W D D4": ("MDY",),
    "W D2 D4": ("MDY",),
}

DATE_FIELD = "date_of_birth"
_LETTER_CLASS_RUN = re.compile(r"[AaL]+")
_NUMERIC_DATE_TEMPLATE = re.compile(r"^D(\d*)([-/.])D(\d*)\2D(\d*)$")
# A date splits into its three fields and the literals between them; a field
# is a digit run or a word, and nothing else.
_DATE_RUN = re.compile(r"(\d+)|([^\W\d_]+)")


def _collapsed_template(value: str) -> str:
    return _LETTER_CLASS_RUN.sub("W", value_template(value))


def date_orders(template: str, origin: ValueOrigin | None = None) -> tuple[str, ...]:
    """The field orders a date template may be read in, best candidate first.

    ``template`` is a :func:`value_template` skeleton with its letter-class
    runs collapsed to ``W`` (:func:`_collapsed_template`). An empty tuple means
    the template is not a date this module reads.
    """
    named = MONTH_NAME_TEMPLATES.get(template)
    if named is not None:
        return named
    fixed = DATE_ORDERS.get(template)
    if fixed is not None:
        return fixed
    match = _NUMERIC_DATE_TEMPLATE.match(template)
    if match is None:
        return ()
    first, separator, middle, last = match.groups()
    widths = [len(part) if part == "" else int(part) for part in (first, middle, last)]
    if widths[0] == 4:
        return ("YMD",)
    if widths[2] != 4:
        return ()
    if separator in "-.":
        return ("DMY",)
    subset = "" if origin is None else origin.subset
    if subset == ANGLOPHONE_SUBSET_NAME:
        region = "" if origin is None else origin.region
        return ("DMY",) if region in DAY_FIRST_ANGLOPHONE_REGIONS else ("MDY",)
    return SLASHED_DATE_ORDERS.get(subset, ("MDY", "DMY"))


def _date_fields(value: str) -> list[tuple[int, int, str]] | None:
    """The three (start, stop, text) runs a date's day, month and year sit in."""
    runs = [(match.start(), match.end(), match.group(0)) for match in _DATE_RUN.finditer(value)]
    return runs if len(runs) == 3 else None


def _month_number(text: str) -> int | None:
    lowered = text.casefold()
    if lowered in MONTH_NAMES:
        return MONTH_NAMES.index(lowered) + 1
    if lowered in MONTH_ABBREVIATIONS:
        return MONTH_ABBREVIATIONS.index(lowered) + 1
    return None


def _read_date(value: str, order: str, runs: Sequence[tuple[int, int, str]]) -> tuple[int, int, int] | None:
    """Read one date under one order, or ``None`` if it is not a valid date."""
    parts: dict[str, int] = {}
    for role, (_, _, text) in zip(order, runs, strict=True):
        if text.isdigit():
            parts[role] = int(text)
        elif role == "M":
            month = _month_number(text)
            if month is None:
                return None
            parts[role] = month
        else:
            return None
    try:
        parsed = date(parts["Y"], parts["M"], parts["D"])
    except ValueError:
        return None
    return parsed.day, parsed.month, parsed.year


def parse_date(value: str, origin: ValueOrigin | None = None) -> tuple[int, int, int] | None:
    """Read a rendered date as ``(day, month, year)``, or ``None``.

    The template decides which orders are candidates and the value decides
    between them: ``25/03/1957`` from a subset written month-first is still
    read day-first, because month 25 is not a date. A value that no candidate
    order reads as a real date (``31/02/1990``) is ``None`` rather than a
    guess.
    """
    runs = _date_fields(value)
    if runs is None:
        return None
    for order in date_orders(_collapsed_template(value), origin):
        parsed = _read_date(value, order, runs)
        if parsed is not None:
            return parsed
    return None


def _render_month(month: int, like: str) -> str | None:
    """The month as the ``like`` run spells it: full name or abbreviation, same case."""
    lowered = like.casefold()
    if lowered in MONTH_NAMES:
        rendered = MONTH_NAMES[month - 1]
    elif lowered in MONTH_ABBREVIATIONS:
        rendered = MONTH_ABBREVIATIONS[month - 1]
    else:
        return None
    if like.isupper():
        return rendered.upper()
    if like[:1].isupper():
        return rendered.capitalize()
    return rendered


def render_date(day: int, month: int, year: int, *, like: str,
                origin: ValueOrigin | None = None) -> str | None:
    """Write a date in the layout of ``like``, or ``None`` if it has none.

    The separators, the field order, the zero padding and the month's spelling
    all come from ``like``; only the numbers are the caller's. ``like`` must be
    a date this module reads, since its own order is what says which of its
    runs is the day and which the month.
    """
    runs = _date_fields(like)
    if runs is None:
        return None
    order = next(
        (candidate for candidate in date_orders(_collapsed_template(like), origin)
         if _read_date(like, candidate, runs) is not None),
        None,
    )
    if order is None:
        return None
    values = {"D": day, "M": month, "Y": year}
    pieces: list[str] = []
    cursor = 0
    for role, (start, stop, text) in zip(order, runs, strict=True):
        pieces.append(like[cursor:start])
        if text.isdigit():
            pieces.append(f"{values[role]:0{len(text)}d}")
        else:
            rendered = _render_month(month, text)
            if rendered is None:
                return None
            pieces.append(rendered)
        cursor = stop
    pieces.append(like[cursor:])
    return "".join(pieces)


def transfer_format(field: str, source_value: str, target_value: str, *,
                    source_origin: ValueOrigin | None = None,
                    target_origin: ValueOrigin | None = None) -> tuple[str, bool]:
    """Write the target's value in the source value's format, if that is exact.

    Returns the value to use and whether the format was transferred. A field
    outside :data:`FORMAT_TRANSFER_FIELDS`, an empty value, or an impossible
    transfer returns the target value unchanged and ``False``; two values that
    already share a format transfer trivially and return ``True``.
    """
    if field not in FORMAT_TRANSFER_FIELDS or not source_value or not target_value:
        return target_value, False
    if field == DATE_FIELD:
        parsed = parse_date(target_value, target_origin)
        if parsed is None:
            return target_value, False
        day, month, year = parsed
        rendered = render_date(day, month, year, like=source_value, origin=source_origin)
        return (target_value, False) if rendered is None else (rendered, True)
    refilled = refill_runs(source_value, target_value)
    return (target_value, False) if refilled is None else (refilled, True)


__all__ = [
    "ANGLOPHONE_SUBSET_NAME",
    "DATE_FIELD",
    "DATE_ORDERS",
    "DAY_FIRST_ANGLOPHONE_REGIONS",
    "EMPTY_VALUE_TEMPLATE",
    "FORMAT_TRANSFER_FIELDS",
    "LONG_VALUE_TEMPLATE",
    "MAXIMUM_TEMPLATED_LENGTH",
    "MONTH_ABBREVIATIONS",
    "MONTH_NAMES",
    "MONTH_NAME_TEMPLATES",
    "SLASHED_DATE_ORDERS",
    "ValueOrigin",
    "character_classes",
    "date_orders",
    "parse_date",
    "refill_runs",
    "render_date",
    "transfer_format",
    "value_origin",
    "value_template",
]
