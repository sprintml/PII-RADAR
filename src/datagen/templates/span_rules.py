"""The two reading rules that decide which profile field an annotated span is rendered from.

A DATE is a birth date only when the text around it says so, and a short ADDRESS
without a digit is a bare place name. The multi-person template build applies
them when it ranks a document's persons (:mod:`.order_personas`), and the
template cache build of the training package applies the same ones when it
plans a template (``src.edit_regen.data.templates.planning``), so both read a
span the same way. Standard library only, and nothing on the way to it imports
more: that second reader runs without the data-creation dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Sequence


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


# A Privasis ADDRESS annotation whose value is one or two words with no digit is
# a sub-part of the record's address -- a bare city, a district -- not the whole
# thing. Rendering it as a `full_address` produced `<5 Manitowish Street>
# Hospital` in every shard inspected, so it is planned as a `city` slot instead.
ADDRESS_SUBPART_WORDS = 2


def address_subpart_is_city(value: str) -> bool:
    """Is this ADDRESS annotation a bare place name rather than a whole address?"""
    words = value.split()
    return (0 < len(words) <= ADDRESS_SUBPART_WORDS
            and not any(character.isdigit() for character in value))
