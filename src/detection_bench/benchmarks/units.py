"""Identifying units of a gold value: the parts of an identifier whose survival still discloses the person.

The span level scores disclosure, not the edit (EVAL_VERSION 17). A gold span is judged on its *identifying
units* -- the local part of an e-mail, the tokens of a name, the digits of a phone number -- with one rule for a
mask and for a surrogate: a unit is *removed* when it no longer appears in the output (a mask fully covers it, or
the rewrite no longer contains it), and the span is `full` when every unit is removed, `missed` when none is (or the
whole value survives), `partial` in between. What is *not* a unit carries no information about the person: the
`gmail.com` of a private address, the `Street` of an address, the `Dr` of a name. So `daniel@gmail.com ->
willard@gmail.com` and `[EMAIL]@gmail.com` both remove the one unit and are `full`, while `daniel@icloud.com` keeps
it and is `missed`. This is the deterministic stand-in for TAB's information-content weighting (Pilán et al. 2022):
given the `@` and the `.`, `gmail` and `com` are predictable, the local part is not.

Per kind (`identifying_units`):

- names (`PERSON_NAME`, every kind naming a person): the alphabetic word tokens of three characters or more (combining
  marks included, so a Devanagari or Thai name is not split at its vowel signs) that are capitalised or belong
  to a script without case (so Devanagari, Thai, Hebrew, Arabic, CJK and Hangul names can be `partial` too), minus
  titles and particles (`NAME_STOP_TOKENS`); matched case-sensitively like `partial_name_leak`, so the common noun
  `bill` does not stand in for `Bill`.
- `USERNAME`: every word token of three characters or more, case-insensitive (handles are).
- `EMAIL`: the tokens of the local part split on `.`, `_`, `-`, `+` (three characters or more, no role accounts like
  `info`, no short number), plus the domain labels other than the public suffix and the public mail providers
  (`PUBLIC_MAIL_PROVIDERS`): `daniel@wayne.de` has the units `daniel` and `wayne`, `daniel@gmail.com` only `daniel`.
  In a rewrite an e-mail unit survives only inside an e-mail-shaped string (`EMAIL_LIKE_RE`, `[at]` and `dot`
  spellings included): the first name in `Dear Mary` is the name span's leak, not the address's.
- addresses (`ADDRESS`, `STREET`): the street name. The address is cut into segments at commas and the like; the
  *street segment* is the first one with a street-type word (`STREET_STOP_TOKENS`: Street, Rd, Rua, Caddesi, רחוב,
  شارع, ถนน ...), else the first one with a number, else the first; its capitalised or caseless-script alphabetic
  tokens minus the street-type words, directionals, particles, the generic address and dwelling vocabulary
  (`ADDRESS_STOP_TOKENS`: County, Route, River, Basement, Cottage, Suite, ...) and the locality words
  (`LOCALITY_TOKENS`, `KOREAN_LOCALITY_SUFFIXES`: countries, large cities, administrative nouns) are the units,
  matched case-sensitively. Numbers are no unit: a house number is too short to be searched for in a text and a
  postcode is locality, like the town -- `Springfield`, `62701`, `Québec` or `Portugal` in an address identify
  nobody on their own, and a surrogate address keeps them by design. A number-only change (`12 Oak Street` ->
  `45 Oak Street`) keeps the one unit and is `missed`; the whole value surviving is `missed` as everywhere.
- numeric identifiers (`DIGIT_KINDS`: phone, card, IBAN, account and document numbers): one *digit unit*, the digits
  of the value with every separator stripped. It survives when a run of `DIGIT_GRAM` (6) consecutive digits of the
  body reappears in the output, whatever the grouping (`326_874_5772`, `+49 (170) 123-4567`), and the whole body
  surviving is the `missed` verdict; a surviving 6-gram alone is a `partial` one (the unit is *partial-only*), and
  a body under `MIN_DIGIT_BODY` digits has no digit unit.
- everything else (dates, ages, cities, IPs, ...): no units; the span is `full` exactly when the value is gone.

`ScrubbedIndex` holds the digit runs and the e-mail-shaped strings of one scrubbed text, built once per record.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from ..random_split.leak_metrics import ValueMatcher, is_name_type

FULL = "full"
PARTIAL = "partial"
MISSED = "missed"

TEXT_UNIT = "text"
EMAIL_UNIT = "email"
DIGIT_UNIT = "digits"
UNIT_KINDS = (TEXT_UNIT, EMAIL_UNIT, DIGIT_UNIT)

USERNAME_KIND = "USERNAME"
EMAIL_KIND = "EMAIL"
ADDRESS_KINDS = frozenset({"ADDRESS", "STREET"})
DIGIT_KINDS = frozenset(
    {
        "PHONE",
        "CREDIT_CARD",
        "IBAN",
        "ACCOUNT_NUMBER",
        "SSN",
        "NATIONAL_ID",
        "TAX_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "GENERIC_ID",
    }
)

# A digit body shorter than this has no digit unit (a four-digit PIN or year would match anywhere); a run of
# `DIGIT_GRAM` consecutive digits of the body surviving in the output is a partial leak of a numeric identifier.
MIN_DIGIT_BODY = 6
DIGIT_GRAM = 6
MIN_UNIT_LEN = 3
# A pure number in an e-mail local part is a unit only from this length on (`john.doe.1985` keeps `1985` out).
MIN_LOCAL_NUMBER_LEN = 6

# Separators a number may be regrouped with; a run of up to two of them between digits is dropped by `DigitIndex`.
DIGIT_SEPARATOR_RE = re.compile(r"(?<=\d)[\s.\-/()_+]{1,2}(?=\d)")
DIGIT_RUN_RE = re.compile(r"\d+")
NON_DIGIT_RE = re.compile(r"\D+")
LOCAL_PART_SPLIT_RE = re.compile(r"[._\-+]+")
# An address is cut into segments (street, locality, postcode, country) at commas, semicolons, pipes and line breaks.
ADDRESS_SEGMENT_RE = re.compile(r"[,;|\n]+|\s[-\u2013]\s")
# An e-mail address as a rewriter may spell it: `mary@example.com`, `mary [at] example.com`, `mary at example dot com`.
# An e-mail unit survives only inside such a string, so the first name in `Dear Mary` does not stand in for the local
# part of `mary@example.com` (that leak is the name span's).
_AT = r"(?:@|[\[({<]\s*at\s*[\])}>]|\s+at\s+)"
_DOT = r"(?:\.|\s*[\[({<]\s*dot\s*[\])}>]\s*|\s+dot\s+)"
EMAIL_LIKE_RE = re.compile(rf"[\w.+\-]+\s*{_AT}\s*[\w\-]+(?:{_DOT}[\w\-]+)+", re.IGNORECASE)

NAME_STOP_TOKENS = frozenset(
    {
        "mrs", "miss", "prof", "sir", "dame", "lady", "lord", "herr", "frau", "señor", "senor", "señora", "senora",
        "monsieur", "madame", "mademoiselle", "pan", "pani", "sri", "shri", "smt", "van", "von", "der", "den", "des",
        "del", "della", "dela", "bin", "ibn", "bint", "abu", "the", "and", "und", "jnr", "snr", "esq", "phd", "md",
    }
)
# The words that say what kind of street or place follows or precedes the name, in the benchmarks' languages; the
# segment holding one of them is the street segment, and none of them is a unit.
STREET_STOP_TOKENS = frozenset(
    {
        "street", "st", "str", "strasse", "straße", "avenue", "ave", "av", "road", "rd", "lane", "ln", "drive", "dr",
        "boulevard", "blvd", "bd", "way", "court", "ct", "place", "pl", "square", "sq", "terrace", "ter", "circle",
        "cir", "highway", "hwy", "freeway", "fwy", "parkway", "pkwy", "route", "rte", "trail", "trl", "path", "row",
        "crescent", "cres", "close", "alley", "walk", "loop", "turnpike", "pike", "landing", "plaza", "promenade",
        "esplanade", "quay", "wharf", "rue", "chemin", "allée", "allee", "impasse", "cours", "quai", "calle", "avenida",
        "carrer", "paseo", "camino", "plaza", "rua", "travessa", "largo", "praça", "praca", "alameda", "via", "viale",
        "corso", "piazza", "vicolo", "platz", "weg", "gasse", "ring", "damm", "chaussee", "ulica", "ul", "aleja", "al",
        "plac", "osiedle", "os", "straat", "laan", "plein", "weg", "gracht", "kade", "gata", "gatan", "vägen", "vagen",
        "vej", "gade", "allé", "utca", "tér", "út", "nábřeží", "náměstí", "ulice", "třída", "улица", "ул", "проспект",
        "пр", "переулок", "пер", "бульвар", "шоссе", "дом", "caddesi", "cadde", "cad", "sokak", "sokağı", "sok",
        "bulvarı", "bulvar", "mahallesi", "mahalle", "mah", "no", "nr", "number", "postcode", "zip", "box", "pobox",
        "רחוב", "רח", "שדרות", "שד", "דרך", "סמטת", "כיכר", "שارع", "شارع", "طريق", "جادة", "زنقة", "حي", "ถนน", "ซอย",
        "ตรอก", "หมู่", "แขวง", "เขต", "ตำบล", "อำเภอ", "จังหวัด", "मार्ग", "रोड", "गली", "सड़क", "नगर", "सेक्टर",
    }
)
# Locality words that are no unit even inside the street segment (an address without commas is one segment):
# administrative nouns, and the countries and large cities of the benchmarks' languages.
LOCALITY_TOKENS = frozenset(
    {
        "república", "republica", "republic", "oriental", "kingdom", "united", "states", "reino", "unido", "république",
        "federal", "federative", "estado", "estados", "provincia", "province", "region", "región", "district",
        "distrito", "municipality", "municipio", "comuna", "canton", "kanton", "barrio", "bairro", "colonia", "zona",
        "quartier", "arrondissement", "bezirk", "gemeinde", "kreis", "landkreis", "gmina", "powiat", "województwo",
        "kommune", "kunta", "län", "fylke", "oblast", "область", "район", "город", "край", "ciudad", "cidade",
        "ville", "stadt", "miasto", "město", "uruguay", "montevideo", "brasil", "brazil", "portugal", "lisboa", "lisbon",
        "porto", "españa", "spain", "madrid", "barcelona", "france", "paris", "lyon", "marseille", "deutschland",
        "germany", "berlin", "münchen", "munich", "hamburg", "köln", "frankfurt", "österreich", "austria", "wien",
        "vienna", "schweiz", "suisse", "switzerland", "zürich", "zurich", "genève", "geneva", "italia", "italy", "roma",
        "rome", "milano", "milan", "torino", "napoli", "nederland", "netherlands", "amsterdam", "rotterdam", "utrecht",
        "belgique", "belgië", "belgium", "brussels", "bruxelles", "brussel", "antwerpen", "polska", "poland",
        "warszawa", "warsaw", "kraków", "krakow", "wrocław", "česko", "czechia", "praha", "prague", "brno", "hungary",
        "magyarország", "budapest", "norge", "norway", "oslo", "bergen", "sverige", "sweden", "stockholm", "göteborg",
        "danmark", "denmark", "københavn", "copenhagen", "aarhus", "suomi", "finland", "helsinki", "ireland", "dublin",
        "england", "scotland", "wales", "london", "manchester", "birmingham", "edinburgh", "canada", "montréal",
        "montreal", "toronto", "québec", "quebec", "ottawa", "vancouver", "calgary", "usa", "america", "méxico",
        "mexico", "bogotá", "bogota", "colombia", "lima", "perú", "peru", "santiago", "chile", "argentina", "buenos",
        "aires", "venezuela", "caracas", "türkiye", "turkey", "istanbul", "i̇stanbul", "ankara", "izmir", "i̇zmir",
        "israel", "ישראל", "ירושלים", "אביב", "חיפה", "egypt", "مصر", "القاهرة", "الرياض", "جدة", "دبي", "بيروت",
        "عمان", "الدوحة", "india", "भारत", "दिल्ली", "मुंबई", "delhi", "mumbai", "bangalore", "bengaluru", "chennai",
        "china", "中国", "北京", "上海", "japan", "日本", "東京", "大阪", "korea", "대한민국", "한국", "서울", "서울특별시",
        "부산", "인천", "대구", "대전", "광주", "울산", "경기도", "thailand", "ประเทศไทย", "กรุงเทพฯ", "กรุงเทพมหานคร",
        "vietnam", "việt", "nam", "hà", "nội", "hồ", "chí", "minh", "singapore", "malaysia", "indonesia", "jakarta",
        "philippines", "manila", "australia", "sydney", "melbourne", "zealand", "auckland", "africa", "nigeria",
        "lagos", "kenya", "nairobi", "russia", "россия", "москва", "ukraine", "україна", "київ", "київ", "greece",
        "athens", "αθήνα", "romania", "bucurești", "bulgaria", "софия", "serbia", "beograd", "croatia", "zagreb",
    }
)
# A Hangul token ending in one of these is a city, province, district, county, town or village, not a street.
KOREAN_LOCALITY_SUFFIXES = "시도구군동읍면"
# Generic address vocabulary that is no unit either: secondary-address words, directionals, particles, and the
# common nouns street names are made of. A surrogate address reuses them, so they would otherwise read as leaks.
ADDRESS_STOP_TOKENS = frozenset(
    {
        "suite", "ste", "apt", "apartment", "app", "appt", "unit", "floor", "fl", "flat", "level", "building", "bldg",
        "block", "blk", "tower", "room", "rm", "office", "dept", "department", "basement", "trailer", "house", "villa",
        "residence", "pod", "mansion", "dorm", "lot", "plot", "sector", "phase", "zone", "wing", "hall", "campus",
        "cottage", "duplex", "triplex", "cabin", "barracks", "condo", "condominium", "palace", "maisonette", "bungalow",
        "fort", "chalet", "loft", "penthouse", "studio", "townhouse", "farmhouse", "hut", "lodge", "manor", "castle",
        "hostel", "hotel", "motel", "inn", "camp", "tent", "houseboat", "boat", "yacht", "caravan", "container",
        "section", "stage", "gate", "entrance", "rear", "front", "side", "corner", "intersection", "junction",
        "roundabout", "near", "opposite", "behind", "next", "beside", "above", "below", "between", "located",
        "residing", "not", "available", "specified", "unknown", "none", "same",
        "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest", "upper", "lower",
        "nord", "sud", "est", "ouest", "norte", "sur", "este", "oeste", "ost", "süd", "sued", "esq", "dto", "izq",
        "der", "den", "des", "les", "las", "los", "del", "della", "dos", "das", "van", "von", "the", "and", "und",
        "aux", "sur", "sous", "bij", "aan", "old", "new", "little", "big", "great", "main", "high", "county", "state",
        "country", "national", "mile", "river", "creek", "rock", "lake", "hill", "hills", "valley", "mount", "mt",
        "park", "ridge", "grove", "meadow", "meadows", "forest", "wood", "woods", "spring", "springs", "bay", "beach",
        "harbor", "harbour", "island", "point", "view", "heights", "garden", "gardens", "farm", "ranch", "estate",
        "estates", "village", "town", "city", "church", "school", "mill", "station", "bridge", "market", "king",
        "queen", "prince", "central", "center", "centre", "industrial", "business", "commercial", "airport",
        "university", "hospital", "memorial", "veterans", "washington", "lincoln", "jefferson", "madison", "franklin",
    }
)
# Labels of a mail domain that name the provider or the public suffix rather than the person or their organisation.
PUBLIC_MAIL_PROVIDERS = frozenset(
    {
        "gmail", "googlemail", "google", "yahoo", "ymail", "rocketmail", "hotmail", "outlook", "live", "msn",
        "icloud", "me", "mac", "aol", "protonmail", "proton", "pm", "gmx", "web", "mail", "email", "e-mail",
        "yandex", "ya", "zoho", "fastmail", "tutanota", "tuta", "hushmail", "mailinator", "qq", "163", "126",
        "sina", "sohu", "naver", "daum", "hanmail", "nate", "wp", "o2", "onet", "interia", "op", "orange",
        "wanadoo", "free", "laposte", "sfr", "t-online", "freenet", "libero", "virgilio", "tin", "alice",
        "seznam", "centrum", "bluewin", "telenet", "skynet", "ziggo", "kpn", "planet", "xs4all", "btinternet",
        "sky", "virginmedia", "talktalk", "comcast", "verizon", "att", "sbcglobal", "cox", "charter", "bell",
        "rogers", "shaw", "telus", "bigpond", "optusnet", "iinet", "xtra", "rediffmail", "rediff", "example",
        "test", "invalid", "localhost", "anonymized-email", "anonymized",
    }
)
PUBLIC_SUFFIX_LABELS = frozenset(
    {"com", "org", "net", "edu", "gov", "mil", "int", "info", "biz", "co", "ac", "or", "ne", "gob", "gouv", "edu"}
)
# Local parts of role accounts rather than people.
ROLE_LOCAL_PARTS = frozenset(
    {
        "info", "contact", "support", "help", "admin", "administrator", "office", "hello", "sales", "press", "team",
        "noreply", "no-reply", "donotreply", "mail", "email", "webmaster", "postmaster", "hostmaster", "root",
        "user", "customer", "service", "services", "billing", "jobs", "careers", "hr", "marketing", "newsletter",
        "news", "media", "privacy", "legal", "security", "abuse", "feedback", "enquiries", "inquiries", "reception",
        "voter", "elections", "election", "test", "example", "demo", "sample", "claims", "orders", "accounts",
        "payments", "invoices", "finance", "recruiting", "recruitment", "partners", "partnerships", "investor",
        "investors", "booking", "bookings", "reservations", "compliance", "notifications", "notification", "alerts",
    }
)


@dataclass(frozen=True)
class Unit:
    """One identifying unit of a gold value.

    `text` is the unit as written in the value, `kind` `TEXT_UNIT` (searched as a word anywhere), `EMAIL_UNIT`
    (searched as a word inside the e-mail-shaped strings of the output) or `DIGIT_UNIT` (the digit body, searched
    through a `ScrubbedIndex`), `ignore_case` how the text search runs. A `partial_only` unit can make a span
    `partial` but never `missed` on its own: a numeric identifier is `missed` only when its whole body survives.
    """

    text: str
    kind: str = TEXT_UNIT
    ignore_case: bool = True
    partial_only: bool = False


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _is_token_char(char: str) -> bool:
    return char.isalnum() or char == "_" or _is_mark(char)


def word_tokens(value: str) -> list[str]:
    """The word tokens of a value: runs of alphanumerics, underscores and combining marks.

    Python's `\\w` leaves the combining marks out, which would split a Devanagari or Thai word at every vowel sign;
    here `राहुल` is one token.
    """
    tokens: list[str] = []
    current: list[str] = []
    for char in value:
        if _is_token_char(char):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def unit_tokens(value: str) -> list[str]:
    """The word tokens of `MIN_UNIT_LEN` characters or more."""
    return [token for token in word_tokens(value) if len(token) >= MIN_UNIT_LEN]


def _is_alpha_token(token: str) -> bool:
    return all(char.isalpha() or _is_mark(char) for char in token) and any(char.isalpha() for char in token)


def _caseless(token: str) -> bool:
    """Whether the token belongs to a script without letter case (CJK, Devanagari, Thai, Hebrew, Arabic, ...)."""
    return token.upper() == token.lower()


def name_units(value: str) -> tuple[Unit, ...]:
    units = []
    for token in unit_tokens(value):
        if not _is_alpha_token(token) or token.casefold() in NAME_STOP_TOKENS:
            continue
        if token[:1].isupper() or _caseless(token):
            units.append(Unit(token, ignore_case=False))
    return tuple(units)


def username_units(value: str) -> tuple[Unit, ...]:
    return tuple(Unit(token) for token in unit_tokens(value))


def email_units(value: str) -> tuple[Unit, ...]:
    local, at, domain = value.rpartition("@")
    if not at:
        return ()
    units = []
    for token in LOCAL_PART_SPLIT_RE.split(local):
        if len(token) < MIN_UNIT_LEN or token.casefold() in ROLE_LOCAL_PARTS:
            continue
        if token.isdigit() and len(token) < MIN_LOCAL_NUMBER_LEN:
            continue
        units.append(Unit(token, kind=EMAIL_UNIT))
    labels = [label for label in domain.split(".") if label]
    for label in labels[:-1]:
        folded = label.casefold()
        if len(label) < MIN_UNIT_LEN or folded in PUBLIC_SUFFIX_LABELS or folded in PUBLIC_MAIL_PROVIDERS:
            continue
        units.append(Unit(label, kind=EMAIL_UNIT))
    return tuple(units)


def _is_locality(token: str) -> bool:
    folded = token.casefold()
    if folded in LOCALITY_TOKENS:
        return True
    return len(token) >= 2 and _caseless(token) and token[-1] in KOREAN_LOCALITY_SUFFIXES and "\uac00" <= token[0] <= "\ud7a3"


def _street_segment(segments: Sequence[str]) -> str:
    """The segment of an address that carries the street: a street-type word, else a number, else the first one."""
    for segment in segments:
        if any(token.casefold() in STREET_STOP_TOKENS for token in word_tokens(segment)):
            return segment
    for segment in segments:
        if any(token.isdigit() for token in word_tokens(segment)):
            return segment
    return segments[0] if segments else ""


def address_units(value: str) -> tuple[Unit, ...]:
    segments = [segment for segment in ADDRESS_SEGMENT_RE.split(value) if segment and segment.strip()]
    units = []
    for token in unit_tokens(_street_segment(segments)):
        folded = token.casefold()
        if not _is_alpha_token(token) or not (token[:1].isupper() or _caseless(token)):
            continue
        if folded in STREET_STOP_TOKENS or folded in ADDRESS_STOP_TOKENS or _is_locality(token):
            continue
        # Case-sensitive like a name token: the `oak` of an oak tree is not the `Oak` of Oak Street.
        units.append(Unit(token, ignore_case=False))
    return tuple(units)


def digit_body(value: str) -> str:
    """The digits of a numeric identifier with every separator dropped."""
    return NON_DIGIT_RE.sub("", value)


def digit_units(value: str) -> tuple[Unit, ...]:
    body = digit_body(value)
    return (Unit(body, kind=DIGIT_UNIT, partial_only=True),) if len(body) >= MIN_DIGIT_BODY else ()


@lru_cache(maxsize=200_000)
def identifying_units(label: str, value: str) -> tuple[Unit, ...]:
    """The identifying units of one gold value (see the module docstring); empty for kinds judged on the whole value."""
    if label == USERNAME_KIND:
        return username_units(value)
    if is_name_type(label):
        return name_units(value)
    if label == EMAIL_KIND:
        return email_units(value)
    if label in ADDRESS_KINDS:
        return address_units(value)
    if label in DIGIT_KINDS:
        return digit_units(value)
    return ()


def _grams(body: str, n: int = DIGIT_GRAM) -> set[str]:
    return {body[i : i + n] for i in range(len(body) - n + 1)}


class ScrubbedIndex:
    """What one scrubbed text (its `match_view`) offers the unit searches, built once per record.

    The digit runs after regrouping separators are dropped (see `DIGIT_SEPARATOR_RE`): `contains_body` answers the
    whole-value question of the numeric kinds (the body is one run: `5551234567` is found in `555-123-4567` and in
    `(555) 123 4567`, not in `55512345678`), `shares_gram` the partial one (some `DIGIT_GRAM` consecutive digits of
    the body survive in a run). `email_like` are the e-mail-shaped strings the e-mail units are searched in.
    """

    def __init__(self, view: str) -> None:
        self._view = view
        stripped = DIGIT_SEPARATOR_RE.sub("", view)
        self._runs = frozenset(DIGIT_RUN_RE.findall(stripped))
        self._grams: frozenset[str] | None = None
        self._email_like: tuple[str, ...] | None = None

    @property
    def email_like(self) -> tuple[str, ...]:
        if self._email_like is None:
            self._email_like = tuple(match.group() for match in EMAIL_LIKE_RE.finditer(self._view))
        return self._email_like

    def contains_body(self, body: str) -> bool:
        return bool(body) and body in self._runs

    def shares_gram(self, body: str) -> bool:
        if len(body) < DIGIT_GRAM:
            return False
        if self._grams is None:
            self._grams = frozenset().union(*(_grams(run) for run in self._runs if len(run) >= DIGIT_GRAM))
        return not _grams(body).isdisjoint(self._grams)


def unit_survives(matcher: ValueMatcher, scrubbed: str, index: ScrubbedIndex, unit: Unit) -> bool:
    """Whether a unit still appears in a scrubbed text.

    A text unit is searched as a whole word anywhere, an e-mail unit as a whole word inside the e-mail-shaped strings
    of the output, a digit unit as a `DIGIT_GRAM` shared with a digit run (`ScrubbedIndex`).
    """
    if unit.kind == DIGIT_UNIT:
        return index.shares_gram(unit.text)
    if unit.kind == EMAIL_UNIT:
        pattern = matcher.pattern(unit.text, unit.ignore_case)
        return any(pattern.search(address) is not None for address in index.email_like)
    return matcher.contains(scrubbed, unit.text, ignore_case=unit.ignore_case)


class Verdict(NamedTuple):
    """A span's outcome (`full` / `partial` / `missed`) and the units that survived, as written."""

    outcome: str
    survivors: tuple[str, ...]


def units_verdict(leaked: bool, units: Sequence[Unit], survivors: Sequence[bool]) -> Verdict:
    """The span verdict from the whole-value leak and the per-unit survivals (see the module docstring)."""
    kept = tuple(unit.text for unit, survived in zip(units, survivors) if survived)
    if leaked:
        return Verdict(MISSED, kept)
    if not units or not any(survivors):
        return Verdict(FULL, kept)
    if all(survivors) and not any(unit.partial_only for unit in units):
        return Verdict(MISSED, kept)
    return Verdict(PARTIAL, kept)


def unit_spans(text: str, start: int, end: int, unit: Unit) -> list[tuple[int, int]]:
    """The `[start, end)` offsets of a unit inside the gold span `text[start:end]`.

    A text unit is found as a whole word inside the span (every occurrence, so a repeated token counts each time);
    the digit unit is the span's digit characters, one interval per digit run.
    """
    span = text[start:end]
    if unit.kind == DIGIT_UNIT:
        return [(start + match.start(), start + match.end()) for match in DIGIT_RUN_RE.finditer(span)]
    flags = re.IGNORECASE if unit.ignore_case else 0
    pattern = re.compile(rf"(?<!\w){re.escape(unit.text)}(?!\w)", flags)
    found = [(start + match.start(), start + match.end()) for match in pattern.finditer(span)]
    if found:
        return found
    # A unit split off a token by the local-part separators (`dana.novak@`) has no word boundary of its own.
    index = span.find(unit.text) if not unit.ignore_case else span.casefold().find(unit.text.casefold())
    return [(start + index, start + index + len(unit.text))] if index >= 0 else []


def covered_verdict(
    units: Sequence[Unit],
    text: str,
    start: int,
    end: int,
    covered: Sequence[bool],
) -> Verdict:
    """The verdict of a gold span under aligned masks, `covered` being one flag per character of `text[start:end]`.

    A text unit is removed when every one of its characters is under a mask, a digit unit when fewer than
    `DIGIT_GRAM` consecutive digits of the span stay uncovered. The span is `full` when every unit is removed,
    `missed` when no unit was touched at all (the masks sit on the separators only, or elsewhere), else `partial`
    -- a half-masked local part included. Without units the whole span is the unit: `full` when fully covered,
    `missed` when untouched, else `partial`.
    """
    if not units:
        share = sum(covered) / len(covered) if covered else 0.0
        return Verdict(FULL if share >= 1.0 else PARTIAL if share > 0.0 else MISSED, ())
    removed: list[bool] = []
    intact: list[bool] = []
    kept: list[str] = []
    for unit in units:
        flags = [covered[offset - start] for lo, hi in unit_spans(text, start, end, unit) for offset in range(lo, hi)]
        if not flags:
            continue
        if unit.kind == DIGIT_UNIT:
            gone = all(flags) or _uncovered_run(flags) < DIGIT_GRAM
        else:
            gone = all(flags)
        removed.append(gone)
        intact.append(not any(flags))
        if not gone:
            kept.append(unit.text)
    if not removed:
        return Verdict(FULL, ())
    if all(intact):
        return Verdict(MISSED, tuple(kept))
    return Verdict(FULL if all(removed) else PARTIAL, tuple(kept))


def _uncovered_run(flags: Sequence[bool]) -> int:
    longest = current = 0
    for flag in flags:
        current = 0 if flag else current + 1
        longest = max(longest, current)
    return longest


def mask_flags(aligned_masks: Sequence[tuple[str, int, int]], start: int, end: int) -> list[bool]:
    """One flag per character of `[start, end)`: whether an aligned mask covers it."""
    flags = [False] * (end - start)
    for _, mask_start, mask_end in aligned_masks:
        lo, hi = max(mask_start, start), min(mask_end, end)
        for offset in range(lo, hi):
            flags[offset - start] = True
    return flags


def surviving_units(
    matcher: ValueMatcher, scrubbed: str, index: ScrubbedIndex, units: Sequence[Unit]
) -> list[bool]:
    return [unit_survives(matcher, scrubbed, index, unit) for unit in units]

