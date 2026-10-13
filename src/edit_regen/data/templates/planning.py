"""Reading one annotated template: which placeholders become edits, and where.

A template carries ``<TYPE>`` placeholders where the upstream annotation found
PII, plus ``kept_pii`` items whose value was left verbatim. Planning decides,
once per template and before any profile is drawn, which of them the document
will rewrite from a profile (:class:`Slot`) and which keep the value the
corpus wrote there.

By default every document is read as one person's. The corpora tell personas
apart -- a therapist's email beside the subject's -- but this build does not: a
mapped placeholder is an edit whoever it was annotated to, so the personas a
template distinguishes share the source profile in the input document and the
target profile in the target. What stays is what the 10M schema has no field
for, and that is copy supervision: PII the model must leave exactly where it is.

A row of the multiperson templates (``persons`` > 1) says instead which person
fills each placeholder: its ``persona`` is the order person, the k-th distinct
value of a field being person k. Planned with ``personas=True``, each slot
keeps that number and the document is rendered from one profile pair per
person (:mod:`~.values`). A mapped placeholder those rows mark 0 (no profile
field) is a disagreement between the two builds' field maps, and refused.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..contracts import PII_TAXONOMY_FIELDS, source_fields
from .corpus import ALL_LANGUAGES

# The taxonomy types the corpora annotate as verbatim `kept_pii` rather than as
# a placeholder, and which the build still rewrites from the profile.
KEPT_TYPES = ("AGE", "SEX", "IP_ADDRESS")
# The placeholder types rendered from a profile, and the profile field each
# takes its value from: the shared taxonomy minus what the corpora keep
# verbatim (KEPT_TYPES above).
def span_fields(taxonomy: Mapping[str, str]) -> dict[str, str]:
    """A taxonomy's placeholder types and the profile field each renders from."""
    return {pii_type: field for pii_type, field in taxonomy.items()
            if pii_type not in KEPT_TYPES}


SPAN_FIELDS = span_fields(PII_TAXONOMY_FIELDS)
# Verbatim (`kept_pii`) labels the 10M schema does have a field for, keyed by
# the label each corpus writes rather than by the taxonomy type: Privasis says
# `SEX` and `IP_ADDRESS`, OpenPII says `GENDER` for the same value spelled as a
# word (`Female`, `Two-spirit`) next to a `SEX` of `M`/`F`, and `IPV4` for an
# IP address. A label left out of this map is copy supervision, so the
# subject's own gender word or IP would never become an edit.
KEPT_FIELDS: dict[str, str] = {
    "AGE": PII_TAXONOMY_FIELDS["AGE"],
    "SEX": PII_TAXONOMY_FIELDS["SEX"],
    "GENDER": PII_TAXONOMY_FIELDS["SEX"],
    "IP_ADDRESS": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
    "IPV4": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
}

# --------------------------------------------------------------------------
# Is this DATE a birth date?
# --------------------------------------------------------------------------

# OpenPII labels birth dates DATE like any other date -- no BOD label exists
# upstream -- so a DATE is a birth date only when the text around it says so,
# in the document's own language. A stem is matched case-insensitively and
# needs a word boundary in front of it, which is what keeps `ur.` from firing
# inside a word; the CJK stems are matched as plain substrings, because every
# CJK character is a word character and nothing separates them.
BIRTH_CUE_STEMS: dict[str, tuple[str, ...]] = {
    "en": ("birth", "born", "birthday", "birthdate"),
    "de": ("geburtsdatum", "geburtstag", "geboren", "geb."),
    "fr": ("naissance", "né(e) le", "née le", "né le"),
    "es": ("nacimiento", "nacido", "nacida", "nació", "f. nac"),
    "pt": ("nascimento", "nascido", "nascida", "nasceu"),
    "it": ("nascita", "nato il", "nata il", "nacque"),
    "nl": ("geboortedatum", "geboren", "geb."),
    "da": ("fødselsdato", "født", "fødselsdag"),
    "sv": ("födelsedatum", "född", "födelsedag"),
    "fi": ("syntymäaika", "syntynyt", "synt."),
    "et": ("sünniaeg", "sündinud", "sünnikuupäev"),
    "lv": ("dzimšanas", "dzimis", "dzimusi", "dz."),
    "lt": ("gimimo", "gimė", "gim."),
    "pl": ("urodzenia", "urodzony", "urodzona", "urodził", "ur."),
    "cs": ("narození", "narozen", "narozena", "nar."),
    "sk": ("narodenia", "narodený", "narodená", "nar."),
    "sl": ("rojstva", "rojen", "rojena", "rojstni"),
    "hr": ("rođenja", "rođen", "rođena", "rodjenja", "rođ."),
    "sr": ("rođenja", "rođen", "rođena", "rodjenja", "rođ.",
           "рођења", "рођен", "рођена"),
    "bg": ("рождена", "роден", "родена", "дата на раждане", "рождение"),
    "ro": ("naștere", "nașterii", "născut", "născută", "nasterii"),
    "hu": ("születés", "született", "szül."),
    "el": ("γέννησης", "γεννήθηκε", "γεννηθείς", "ημερομηνία γέννησης"),
    "id": ("lahir", "tanggal lahir", "kelahiran"),
    "ms": ("lahir", "tarikh lahir", "kelahiran"),
    "tl": ("kapanganakan", "ipinanganak", "kaarawan"),
    "vi": ("ngày sinh", "sinh ngày", "sinh nhật", "năm sinh"),
    "ja": ("生年月日", "誕生日", "生まれ"),
    "ko": ("생년월일", "생일", "출생"),
    "zh": ("出生日期", "出生", "生日", "生於", "生于"),
}
# Added to every language: the corpora write the English abbreviation inside
# non-English forms (`DOB:` on a German registration card).
BIRTH_CUE_UNIVERSAL_STEMS = ("dob", "d.o.b")
# Languages whose stems have no word boundary to anchor to.
BIRTH_CUE_SUBSTRING_LANGUAGES = frozenset({"ja", "ko", "zh"})
BIRTH_CUE_ALL = "all"
# Code points searched before the date, on its own line. 48 rather than 40
# because `Ημερομηνία γέννησης:` and `Tanggal lahir yang tercatat:` overflow 40.
BIRTH_CUE_WINDOW = 48
# ... and after it, on its own line, for `12/03/1970 (date of birth)` and
# `</strong>: Date of Birth`, which is 1% of the English BOD spans.
BIRTH_CUE_TRAILING_WINDOW = 24
# When a date stands alone on its line -- only whitespace or markup in front of
# it -- the line above is its label (`<birth_date>` above a bare value, a form's
# `Date of birth:` then the value), another 1%.
BIRTH_CUE_BARE_LINE = re.compile(r"^(?:<[^<>]*>|[\s*#|>`\-])*$")


def _compile_birth_cue(stems: Sequence[str], *,
                       substrings: Sequence[str] = ()) -> re.Pattern:
    """One language's cue: bounded stems, plus unbounded ones where needed."""
    def body(items: Sequence[str]) -> str:
        return "|".join(re.escape(item)
                        for item in sorted(set(items), key=len, reverse=True))

    branches = [rf"(?<!\w)(?:{body([*stems, *BIRTH_CUE_UNIVERSAL_STEMS])})"]
    if substrings:
        branches.append(f"(?:{body(substrings)})")
    return re.compile("|".join(branches), re.IGNORECASE)


BIRTH_CUE: dict[str, re.Pattern] = {
    language: _compile_birth_cue(
        () if language in BIRTH_CUE_SUBSTRING_LANGUAGES else stems,
        substrings=stems if language in BIRTH_CUE_SUBSTRING_LANGUAGES else (),
    )
    for language, stems in BIRTH_CUE_STEMS.items()
}
# The fallback for a row whose language the table does not name: every stem of
# every language at once. It is what a caller with no language gets.
BIRTH_CUE[BIRTH_CUE_ALL] = _compile_birth_cue(
    [stem for language, stems in BIRTH_CUE_STEMS.items() for stem in stems
     if language not in BIRTH_CUE_SUBSTRING_LANGUAGES],
    substrings=[stem for language in sorted(BIRTH_CUE_SUBSTRING_LANGUAGES)
                for stem in BIRTH_CUE_STEMS[language]],
)


def birth_cue(language: str | None) -> re.Pattern:
    """The cue pattern one document's language is read with."""
    return BIRTH_CUE.get(str(language or "").lower(), BIRTH_CUE[BIRTH_CUE_ALL])


def has_birth_cue(template: str, start: int, end: int, cue: re.Pattern) -> bool:
    """Does the text around ``template[start:end]`` say this date is a birth date?

    Three places are read, all bounded so that a form's `Date of Birth:` label
    cannot claim an unrelated date further down: the same line before the date,
    the same line after it, and -- only where the date stands alone on its line
    -- the line above.
    """
    line_start = template.rfind("\n", 0, start) + 1
    if cue.search(template[max(line_start, start - BIRTH_CUE_WINDOW):start]):
        return True
    newline = template.find("\n", end)
    line_end = len(template) if newline == -1 else newline
    if cue.search(template[end:min(line_end, end + BIRTH_CUE_TRAILING_WINDOW)]):
        return True
    if line_start and BIRTH_CUE_BARE_LINE.match(template[line_start:start]):
        previous = template.rfind("\n", 0, line_start - 1) + 1
        return bool(cue.search(template[previous:line_start - 1]))
    return False


# --------------------------------------------------------------------------
# Slots
# --------------------------------------------------------------------------

# A Privasis ADDRESS annotation whose value is one or two words with no digit is
# a sub-part of the record's address -- a bare city, a district -- not the whole
# thing. Rendering it as a `full_address` produced `<5 Manitowish Street>
# Hospital` in every shard inspected, so it is planned as a `city` slot instead.
ADDRESS_SUBPART_WORDS = 2


@dataclass(frozen=True)
class Slot:
    """One span to fill from a profile, in filled-template coordinates.

    ``original`` is the value the upstream annotation found there -- the
    template itself holds a placeholder at ``start:end``. It is what the
    surface form of a rendered `sex` is matched to, what decides whether a
    street was written with its number, and what tells two annotations of one
    address apart from two different addresses.
    """

    start: int
    end: int
    pii_type: str
    original: str
    # The order person whose profile pair renders this slot, 1-based. Every
    # slot of a one-person document is person 1.
    persona: int = 1


class UnownedSlot(ValueError):
    """A placeholder this build renders from a profile that the row says no person owns."""


def required_fields(pii_type: str) -> tuple[str, ...]:
    """The profile fields a slot of this type has to be rendered from."""
    return source_fields(pii_type)


def address_subpart_is_city(value: str) -> bool:
    """Is this ADDRESS annotation a bare place name rather than a whole address?"""
    words = value.split()
    return (0 < len(words) <= ADDRESS_SUBPART_WORDS
            and not any(character.isdigit() for character in value))


def mapped_field(span: Mapping[str, Any], template: str,
                 language: str | None = None, *,
                 fields: Mapping[str, str] = SPAN_FIELDS) -> str | None:
    """Which profile field replaces one annotated span, if any.

    ``language`` selects the birth-cue vocabulary the surrounding text is read
    with; without one every language's stems are tried at once.
    """
    if span["type"] == "DATE":
        return ("date_of_birth"
                if has_birth_cue(template, span["start"], span["end"], birth_cue(language))
                else None)
    field = fields.get(span["type"])
    if field == "full_address" and address_subpart_is_city(str(span.get("value") or "")):
        return "city"
    return field


def _kept_eligible(field: str, value: str) -> bool:
    if field == "age":
        return value.isdigit()
    if field == "sex":
        return value.replace("-", "").isalpha()
    return bool(value)


def plan_template(template: str, spans: Sequence[Mapping[str, Any]],
                  kept_pii: Sequence[Mapping[str, Any]], *,
                  language: str | None = None,
                  corpus: str | None = None,
                  fields: Mapping[str, str] = SPAN_FIELDS,
                  personas: bool = False) -> tuple[str, list[Slot], Counter]:
    """Fill every unmapped placeholder and return the slots left to render.

    Returns the filled text, the slots a profile will be drawn for, and counts
    of what was filled instead (``unmapped_<TYPE>``). A placeholder whose type
    the 10M schema has no field for takes its original value in both documents,
    which is the copy supervision this cache carries.

    ``language`` is the code the template row carries. It selects the birth-cue
    vocabulary a ``DATE`` is read against (:func:`birth_cue`); without one every
    language's stems are tried at once. With ``corpus``, the row's source, it is
    also what the ``field_date_of_birth_<corpus>_<lang>`` and
    ``unmapped_DATE_<corpus>_<lang>`` tallies are keyed on. Both are needed to
    read them: the two corpora annotate dates for entirely different reasons --
    15% of OpenPII's English dates are birth dates against 0.3% of Privasis',
    whose records are mostly appointment and admission dates -- so one rate over
    both says nothing about whether the cue fired.

    ``fields`` is the placeholder-type map the build's mixture renders,
    ``span_fields(mixture.taxonomy)``; the default is v7's.

    ``personas`` reads each slot's person off its annotation's ``persona``
    (the multiperson rows' order person) instead of making it person 1, and
    raises :class:`UnownedSlot` for a slot annotated 0.
    """

    def owner(item: Mapping[str, Any]) -> int:
        if not personas:
            return 1
        persona = int(item.get("persona") or 0)
        if persona < 1:
            raise UnownedSlot(f"{item.get('type') or item.get('label')} at {item['start']} "
                              "is rendered from a profile but marked persona 0")
        return persona

    counts: Counter = Counter()
    items: list[tuple[int, int, str, str, str, int]] = []
    tag = "_".join(part for part in (corpus, language or ALL_LANGUAGES) if part)
    for span in sorted((dict(span) for span in spans),
                       key=lambda item: (item["start"], item["end"])):
        field = mapped_field(span, template, language, fields=fields)
        if field is not None:
            # A Privasis ADDRESS annotation that is really a bare place name
            # (`address_subpart_is_city`); counted so the build says how many
            # `<5 Manitowish Street>` renders it stopped producing.
            if field == "city" and span["type"] == "ADDRESS":
                counts["address_subpart_as_city"] += 1
            if field == "date_of_birth" and span["type"] == "DATE":
                counts[f"field_date_of_birth_{tag}"] += 1
            items.append((span["start"], span["end"], "slot", field,
                          str(span.get("value") or ""), owner(span)))
            continue
        items.append((span["start"], span["end"], "fill", span["value"], "", 0))
        counts[f"unmapped_{span['type']}"] += 1
        if span["type"] == "DATE":
            counts[f"unmapped_DATE_{tag}"] += 1
    for kept in kept_pii:
        field = KEPT_FIELDS.get(kept["label"])
        if field and _kept_eligible(field, kept["value"]):
            items.append((kept["start"], kept["end"], "slot", field, kept["value"],
                          owner(kept)))
    items.sort(key=lambda item: (item[0], item[1]))

    parts: list[str] = []
    slots: list[Slot] = []
    cursor = delta = 0
    for start, end, kind, payload, original, persona in items:
        if start < cursor or end > len(template):
            raise ValueError("Template annotations overlap or fall outside the text")
        parts.append(template[cursor:start])
        if kind == "fill":
            parts.append(payload)
            delta += len(payload) - (end - start)
        else:
            slots.append(Slot(start + delta, end + delta, payload, original, persona))
            parts.append(template[start:end])
        cursor = end
    parts.append(template[cursor:])
    return "".join(parts), slots, counts


__all__ = [
    "ADDRESS_SUBPART_WORDS",
    "BIRTH_CUE",
    "BIRTH_CUE_ALL",
    "BIRTH_CUE_BARE_LINE",
    "BIRTH_CUE_STEMS",
    "BIRTH_CUE_SUBSTRING_LANGUAGES",
    "BIRTH_CUE_TRAILING_WINDOW",
    "BIRTH_CUE_UNIVERSAL_STEMS",
    "BIRTH_CUE_WINDOW",
    "KEPT_FIELDS",
    "KEPT_TYPES",
    "SPAN_FIELDS",
    "Slot",
    "UnownedSlot",
    "address_subpart_is_city",
    "birth_cue",
    "has_birth_cue",
    "mapped_field",
    "plan_template",
    "required_fields",
    "span_fields",
]
