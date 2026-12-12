"""How a birth date is written into a document, in the template's own language.

The pool states one ``date_of_birth`` per profile in whatever format its subset
happened to render -- ``07/06/1957`` for one, ``1957-06-07`` for another -- and
before this the document simply repeated it. A model trained that way sees the
conditioning profile's date and the document's date as the same string, so
nothing ever asks it to write a date the way the surrounding text writes one.

Here a format is *drawn* instead, per document, and both sides of the pair are
rendered with it: the source date in the document and the target the model has
to produce differ in their digits and never in their layout. The profile in the
prefix keeps the pool's own rendering, so the supervision is exactly "read this
date, write it the way this document writes dates".

Every language gets :data:`NUMERIC_FORMATS`, which name no month and so are
correct everywhere, plus ten localized layouts from its family
(:data:`FAMILY_FORMATS`) filled from :data:`MONTH_NAMES`. A language the table
does not name falls back to English, which is also what a row with no language
gets.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

# Layouts that name no month, so a document of any language may use them. They
# are the first six entries of every language's inventory, which is what makes
# `statistics.date_format_0..5` mean the same thing across languages.
NUMERIC_FORMATS: tuple[str, ...] = (
    "{D}/{M}/{Y}",
    "{M}/{D}/{Y}",
    "{Y}-{M}-{D}",
    "{D}.{M}.{Y}",
    "{D}-{M}-{Y}",
    "{d}/{m}/{Y}",
)

# Ten localized layouts per family. `{d}`/`{m}` are unpadded, `{D}`/`{M}` are
# two digits, `{Y}`/`{y}` are the four- and two-digit year, `{month}`/`{mon}`
# are the month's name and its abbreviation as the language writes them --
# already in the case that language writes, so nothing here recapitalizes them
# and `17 Mai 1992` cannot happen to a French row. `{ord}` is the English
# ordinal suffix and is empty everywhere else.
FAMILY_FORMATS: dict[str, tuple[str, ...]] = {
    # `17 May 1992`: a bare space between the day and the month's name.
    "plain": (
        "{d} {month} {Y}", "{D} {month} {Y}", "{d} {mon} {Y}",
        "{D} {mon} {Y}", "{d}-{mon}-{Y}", "{d}/{mon}/{Y}",
        "{d} {month}, {Y}", "{d} {month} {y}", "{D}-{mon}-{Y}",
        "{d} {mon}. {Y}",
    ),
    # `17. Mai 1992`: the day is an ordinal and carries a full stop.
    "dot": (
        "{d}. {month} {Y}", "{D}. {month} {Y}", "{d}. {mon} {Y}",
        "{D}. {mon} {Y}", "{d}. {month} {y}", "{d}.{M}.{Y}",
        "{D}.{M}.{Y}", "{d}. {mon}. {Y}", "{d}. {month}, {Y}",
        "{d} {month} {Y}",
    ),
    # `17 de mayo de 1992`: the Iberian connector.
    "de": (
        "{d} de {month} de {Y}", "{D} de {month} de {Y}",
        "{d} de {mon} de {Y}", "{d} de {mon}. de {Y}",
        "{d} de {month} de {y}", "{d} de {month}, {Y}",
        "{D} de {mon}. de {Y}", "{d}-{mon}-{Y}",
        "{d} {month} {Y}", "{d}/{mon}/{Y}",
    ),
    # English writes the month first as often as last, and ordinals at all.
    "en": (
        "{d} {month} {Y}", "{month} {d}, {Y}", "{month} {D}, {Y}",
        "{d} {mon} {Y}", "{mon} {d}, {Y}", "{d}{ord} {month} {Y}",
        "{month} {d}{ord}, {Y}", "{d}-{mon}-{Y}", "{D} {month} {Y}",
        "{mon} {D}, {Y}",
    ),
    # `1992. május 17.`: Hungarian puts the year first and closes with a stop.
    "hu": (
        "{Y}. {month} {d}.", "{Y}. {month} {D}.", "{Y}. {mon}. {d}.",
        "{Y}.{M}.{D}.", "{Y}. {M}. {D}.", "{Y}. {month} {d}",
        "{Y}. {month} {D}", "{d}. {month} {Y}", "{Y}-{M}-{D}",
        "{Y}. {mon} {d}.",
    ),
    # `ngày 17 tháng 5 năm 1992`: Vietnamese names the units, not the month.
    "vi": (
        "ngày {d} tháng {m} năm {Y}", "ngày {D} tháng {M} năm {Y}",
        "{d} tháng {m}, {Y}", "{d} tháng {m} năm {Y}", "{d}/{m}/{Y}",
        "{D}/{M}/{Y}", "{d}-{m}-{Y}", "{D}-{M}-{Y}", "{d}.{m}.{Y}",
        "tháng {m} ngày {d}, {Y}",
    ),
    # `1992年5月17日`: year first, each field closed by its own unit character.
    "cjk": (
        "{Y}年{m}月{d}日", "{Y}年{M}月{D}日", "{Y} 年 {m} 月 {d} 日",
        "{Y}/{M}/{D}", "{Y}-{M}-{D}", "{Y}.{M}.{D}", "{Y}/{m}/{d}",
        "{Y}.{m}.{d}", "{Y}-{m}-{d}", "{M}/{D}/{Y}",
    ),
    # Korean writes the same units with a space after each.
    "ko": (
        "{Y}년 {m}월 {d}일", "{Y}년 {M}월 {D}일", "{Y}년{m}월{d}일",
        "{Y}. {M}. {D}.", "{Y}.{M}.{D}", "{Y}.{M}.{D}.", "{Y}-{M}-{D}",
        "{Y}/{M}/{D}", "{Y}.{m}.{d}", "{Y}-{m}-{d}",
    ),
}

# The month names a date is written with, which for several languages is not
# the nominative the calendar lists: Polish, Czech, Croatian and Greek all put
# the month in the genitive inside a date (`17 maja`, not `17 maj`). The
# abbreviation is the first three characters of the name, which is the
# convention every one of these languages abbreviates by.
#
# The keys are the thirty the template corpora carry, the same set
# `BIRTH_CUE_STEMS` of `src.datagen.templates.span_rules` reads. `ja`, `ko`
# and `zh` state no names: their families number the month.
MONTH_NAMES: dict[str, tuple[str, ...]] = {
    "en": ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"),
    "de": ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
           "August", "September", "Oktober", "November", "Dezember"),
    "fr": ("janvier", "février", "mars", "avril", "mai", "juin", "juillet",
           "août", "septembre", "octobre", "novembre", "décembre"),
    "es": ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
           "agosto", "septiembre", "octubre", "noviembre", "diciembre"),
    "pt": ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
           "agosto", "setembro", "outubro", "novembro", "dezembro"),
    "it": ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
           "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"),
    "nl": ("januari", "februari", "maart", "april", "mei", "juni", "juli",
           "augustus", "september", "oktober", "november", "december"),
    "da": ("januar", "februar", "marts", "april", "maj", "juni", "juli",
           "august", "september", "oktober", "november", "december"),
    "sv": ("januari", "februari", "mars", "april", "maj", "juni", "juli",
           "augusti", "september", "oktober", "november", "december"),
    "fi": ("tammikuuta", "helmikuuta", "maaliskuuta", "huhtikuuta",
           "toukokuuta", "kesäkuuta", "heinäkuuta", "elokuuta", "syyskuuta",
           "lokakuuta", "marraskuuta", "joulukuuta"),
    "et": ("jaanuar", "veebruar", "märts", "aprill", "mai", "juuni", "juuli",
           "august", "september", "oktoober", "november", "detsember"),
    "lv": ("janvāris", "februāris", "marts", "aprīlis", "maijs", "jūnijs",
           "jūlijs", "augusts", "septembris", "oktobris", "novembris",
           "decembris"),
    "lt": ("sausio", "vasario", "kovo", "balandžio", "gegužės", "birželio",
           "liepos", "rugpjūčio", "rugsėjo", "spalio", "lapkričio", "gruodžio"),
    "pl": ("stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca",
           "lipca", "sierpnia", "września", "października", "listopada",
           "grudnia"),
    "cs": ("ledna", "února", "března", "dubna", "května", "června",
           "července", "srpna", "září", "října", "listopadu", "prosince"),
    "sk": ("januára", "februára", "marca", "apríla", "mája", "júna", "júla",
           "augusta", "septembra", "októbra", "novembra", "decembra"),
    "sl": ("januar", "februar", "marec", "april", "maj", "junij", "julij",
           "avgust", "september", "oktober", "november", "december"),
    "hr": ("siječnja", "veljače", "ožujka", "travnja", "svibnja", "lipnja",
           "srpnja", "kolovoza", "rujna", "listopada", "studenoga",
           "prosinca"),
    "sr": ("januara", "februara", "marta", "aprila", "maja", "juna", "jula",
           "avgusta", "septembra", "oktobra", "novembra", "decembra"),
    "bg": ("януари", "февруари", "март", "април", "май", "юни", "юли",
           "август", "септември", "октомври", "ноември", "декември"),
    "ro": ("ianuarie", "februarie", "martie", "aprilie", "mai", "iunie",
           "iulie", "august", "septembrie", "octombrie", "noiembrie",
           "decembrie"),
    "hu": ("január", "február", "március", "április", "május", "június",
           "július", "augusztus", "szeptember", "október", "november",
           "december"),
    "el": ("Ιανουαρίου", "Φεβρουαρίου", "Μαρτίου", "Απριλίου", "Μαΐου",
           "Ιουνίου", "Ιουλίου", "Αυγούστου", "Σεπτεμβρίου", "Οκτωβρίου",
           "Νοεμβρίου", "Δεκεμβρίου"),
    "id": ("Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
           "Agustus", "September", "Oktober", "November", "Desember"),
    "ms": ("Januari", "Februari", "Mac", "April", "Mei", "Jun", "Julai",
           "Ogos", "September", "Oktober", "November", "Disember"),
    "tl": ("Enero", "Pebrero", "Marso", "Abril", "Mayo", "Hunyo", "Hulyo",
           "Agosto", "Setyembre", "Oktubre", "Nobyembre", "Disyembre"),
    "vi": (), "ja": (), "ko": (), "zh": (),
}

# Which family writes each language's dates. The bare `plain` spacing is the
# majority; `dot` is the languages that write the day as an ordinal.
LANGUAGE_FAMILIES: dict[str, str] = {
    "en": "en",
    "es": "de", "pt": "de",
    "hu": "hu", "vi": "vi", "ja": "cjk", "zh": "cjk", "ko": "ko",
    **{language: "dot" for language in
       ("de", "da", "cs", "sk", "sl", "hr", "sr", "et", "fi", "lv")},
    **{language: "plain" for language in
       ("fr", "it", "nl", "sv", "lt", "pl", "bg", "ro", "el", "id", "ms",
        "tl")},
}
DEFAULT_LANGUAGE = "en"
# Indexed by the day's last digit; 11, 12 and 13 are the exception the
# function handles, and every other digit is `th`.
ENGLISH_ORDINALS = ("th", "st", "nd", "rd", "th", "th", "th", "th", "th", "th")


def _language(language: str | None) -> str:
    code = str(language or "").lower()
    return code if code in LANGUAGE_FAMILIES else DEFAULT_LANGUAGE


def date_formats(language: str | None) -> tuple[str, ...]:
    """Every layout one language's documents may write a birth date in.

    The six numeric layouts first, in :data:`NUMERIC_FORMATS` order, then the
    ten of the language's family. The order is stable, so a format's index is
    what the build tallies.
    """
    return (*NUMERIC_FORMATS, *FAMILY_FORMATS[LANGUAGE_FAMILIES[_language(language)]])


def english_ordinal(day: int) -> str:
    """``st``/``nd``/``rd``/``th`` for a day of the month."""
    if 11 <= int(day) % 100 <= 13:
        return "th"
    return ENGLISH_ORDINALS[int(day) % 10]


def render_date(day: int, month: int, year: int, layout: str, *,
                language: str | None = None) -> str:
    """Write one date in ``layout``, naming months as ``language`` names them."""
    code = _language(language)
    names = MONTH_NAMES.get(code) or MONTH_NAMES[DEFAULT_LANGUAGE]
    name = names[int(month) - 1]
    abbreviation = name[:3]
    return layout.format(
        d=int(day), D=f"{int(day):02d}", m=int(month), M=f"{int(month):02d}",
        Y=f"{int(year):04d}", y=f"{int(year) % 100:02d}",
        month=name, mon=abbreviation,
        ord=english_ordinal(day) if code == DEFAULT_LANGUAGE else "",
    )


def draw_date_format(rng: random.Random, language: str | None = None) -> tuple[int, str]:
    """Draw one layout for a document, as its index and its pattern.

    Uniform over the sixteen, so a document is as likely to write a month's
    name as a digit run. The index is what the manifest tallies
    (``statistics.date_format_<index>``); 0-5 are the numeric layouts in every
    language and 6-15 are the drawing language's own.
    """
    layouts = date_formats(language)
    index = rng.randrange(len(layouts))
    return index, layouts[index]


def language_formats(languages: Sequence[str]) -> dict[str, list[str]]:
    """The inventory each language actually renders, for the cache manifest."""
    return {language: list(date_formats(language)) for language in languages}


__all__ = [
    "DEFAULT_LANGUAGE",
    "ENGLISH_ORDINALS",
    "FAMILY_FORMATS",
    "LANGUAGE_FAMILIES",
    "MONTH_NAMES",
    "NUMERIC_FORMATS",
    "date_formats",
    "draw_date_format",
    "english_ordinal",
    "language_formats",
    "render_date",
]
