"""People per document, counted from the gold spans alone, and the value keys distinct values are counted in.

PII-RADAR rewrites a document from ONE sampled profile (one per piece of up to 8,192 tokens, one value per field), and
its training folds every person of a template onto that profile. So the rules here say how many people the gold
annotates and how many profiles a document would need:

- *Persons* (`count_persons`): the `PERSON_NAME` mentions grouped into the fewest people the gold allows. Adjacent parts
  of different slots fuse into one name (Nemotron's `first_name` + `last_name`); a mention whose tokens all occur in
  another is that person (`Mr. Smith` in `John Smith`, `健太郎` in `佐藤健太郎`); the single parts left pair up across
  slots. Transliterations (`Rahul Sharma` / `राहुल शर्मा`), inflected surnames and handles are not merged.
- *Profiles needed*: the larger of the persons and the most distinct values of one identity kind (`IDENTITY_KINDS`,
  `identity_key`), so no two distinct gold values share a surrogate: a work and a private e-mail need two profiles.
- *Other fields* (`other_field_key`): the same distinct counts for the quasi-identifiers and the address.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Final

import phonenumbers

from ..common.dates import PARSE_DATE_FORMATS
from ..common.text import strip_diacritics
from ..pii_quality.checks.contact import AT_TOKEN_RE, DOT_TOKEN_RE, SPACED_SEPARATOR_RE

# Bump when a counting rule or a column changes; every cached table is then rebuilt.
PERSONS_VERSION: Final = 2
NAME_LABEL: Final = "PERSON_NAME"
IP_KIND: Final = "IP"
# The kinds a profile holds one value of that each identify one person, so a second distinct value needs a second
# profile. Address, city, postcode, country, age and sex are left out: people share them (one family's address) or
# they identify nobody. Both IP versions fill the profile's one `ip_address`.
IDENTITY_KINDS: Final = (
    "EMAIL", "USERNAME", "PHONE", "DOB", "CREDIT_CARD", "SSN", "NATIONAL_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE",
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
# pii-masking-300k's `SECADDRESS` (`Apt 42`, `Barracks 527`) is a unit designator PII-RADAR copies, no profile address.
NON_ADDRESS_SOURCE_LABELS: Final = frozenset({"secaddress"})
# Nemotron-PII and REDACT file states, counties and free locations (`Lyngby Campus, bygning 4`) under CITY.
NON_CITY_SOURCE_SUFFIXES: Final = ("state", "county", "location")
MAX_AGE: Final = 120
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
            "male",
        ),
        **dict.fromkeys(
            ("f", "female", "woman", "w", "weiblich", "v", "vrouw", "femme", "femm", "feminin", "feminine",
             "femenino", "feminino", "sexofeminino", "femininacisgenero", "femmina", "femminile", "sexfemale",
             "zfemale", "k", "kadin", "kadi", "kvinna", "kvinne", "kvinde", "nainen", "zena", "no", "ж", "женский",
             "женскогопола", "женскомуполу", "女", "女性", "여", "여성", "נקבה", "أنثى", "หญง", "เพศหญง", "महल"),
            "female",
        ),
        **dict.fromkeys(
            ("o", "a", "x", "other", "anders", "anderes", "autre", "altro", "otro", "divers", "nonbinary",
             "nonbinaire", "nonbinario", "nobinario", "naobinario", "nichtbinar", "nietbinair", "nembinaris",
             "genderqueer", "genderfluid", "genderdiverse", "gendernonconforming", "genderexpansive", "agender",
             "androgynous", "neutrois", "pangender", "polygender", "demiboy", "demigirl", "twospirit", "transgender",
             "trans"),
            "other",
        ),
        **dict.fromkeys(
            ("prefernottodisclose", "preferenepasdivulguer", "bevorzugekeineangabe", "keineangabe",
             "prefieronorevelar", "preferisconondivulgare", "verkiesomnietteonthullen", "verkiestomnietteonthullen",
             "verkiestnietbekendtemaken", "unknown", "na"),
            "undisclosed",
        ),
    }
)
# A country code is at most three letters, and counts once with the country it abbreviates (`distinct_values`); the
# United Kingdom's codes do not pick out the letters of its name, so they are mapped onto it.
COUNTRY_CODE_LENGTH: Final = 3
COUNTRY_KEY_BY_CODE: Final = MappingProxyType({"gb": "unitedkingdom", "gbr": "unitedkingdom", "uk": "unitedkingdom"})
# Nemotron-PII writes field names as countries (`Destination Country`, `your country`).
COUNTRY_PLACEHOLDER: Final = "country"
# Privasis repeats a value inside a labeled spelling of it (`539284761` and `passport 539284761`), so a value found
# inside a longer one of its kind is that value; never for a date, an IP address (`10.0.0.1` in `10.0.0.12`), a sex
# (`male` in `female`) or an age.
WHOLE_VALUE_KINDS: Final = frozenset({"DOB", IP_KIND, SEX_KIND, AGE_KIND})
MIN_CONTAINED_KEY: Final = 4
MIN_BIRTH_YEAR: Final = 1900
DIGITS_RE: Final = re.compile(r"\d+")
ALNUM_RE: Final = re.compile(r"[^\W_]+", re.UNICODE)
LOCAL_PART_SPLIT_RE: Final = re.compile(r"[._\-+]+")
# Local parts of role accounts rather than people.
ROLE_LOCAL_PARTS: Final = frozenset(
    {"info", "contact", "support", "help", "admin", "administrator", "office", "hello", "sales", "press", "team",
     "noreply", "no-reply", "donotreply", "mail", "email", "webmaster", "postmaster", "hostmaster", "root",
     "user", "customer", "service", "services", "billing", "jobs", "careers", "hr", "marketing", "newsletter",
     "news", "media", "privacy", "legal", "security", "abuse", "feedback", "enquiries", "inquiries", "reception",
     "voter", "elections", "election", "test", "example", "demo", "sample", "claims", "orders", "accounts",
     "payments", "invoices", "finance", "recruiting", "recruitment", "partners", "partnerships", "investor",
     "investors", "booking", "bookings", "reservations", "compliance", "notifications", "notification", "alerts"}
)
# The data universe of the benchmark exports (`eval.DATA_UNIVERSE`), so a rerun judges every birth date at one age.
REFERENCE_DATE: Final = date(2026, 9, 2)
DATE_FORMATS: Final = (
    *PARSE_DATE_FORMATS, "%d.%m.%y", "%d-%m-%y", "%d %b, %Y", "%d %B, %Y", "%b %d %Y", "%b. %d, %Y", "%d-%b-%Y",
    "%d-%B-%Y", "%d %b. %Y", "%Y%m%d",
)
ORDINAL_RE: Final = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
FOUR_DIGIT_RE: Final = re.compile(r"\d{4}")

# The source labels (casefolded; exact, or the `_` suffix of a role key such as Privasis' `claimant_first_name`) of
# the spans that annotate one part of a name, and that part's slot. Every other name label annotates a whole name.
PART_SLOT_BY_SOURCE_LABEL: Final = MappingProxyType(
    {"first_name": "given", "first_given_name": "given", "givenname1": "given", "givenname2": "second given",
     "middle_name": "middle", "preferred_name": "preferred", "last_name": "family", "last_family_name": "family",
     "lastname1": "family", "lastname2": "second family", "lastname3": "third family"}
)
# Privasis-Zero files a few organizations, events and amounts under name keys (`initiative_name`, `facility_2_name`,
# `amount_paid_by_patient`); a name span whose source label holds one of these words names no person.
NON_PERSON_KEY_TOKENS: Final = frozenset(
    {"academy", "amount", "bake", "barge", "blog", "branch", "calls", "center", "centre", "circle", "collection",
     "company", "competition", "compound", "cooperative", "facility", "force", "form", "forum", "grant",
     "initiative", "journal", "library", "marathon", "movement", "order", "podcast", "prison", "protocol",
     "retreat", "scholarship", "summit", "test", "time", "trial", "union", "venture"}
)
SOURCE_LABEL_SPLIT_RE: Final = re.compile(r"[^0-9a-z]+")
# Privasis tags pronouns as names (`his`, `him`); they, the titles and the particles carry no name. The dotted titles
# (`Sr.`, `Fr.`) and the suffixes are stop tokens too.
PRONOUNS: Final = frozenset(
    {"i", "me", "my", "mine", "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs", "we", "us",
     "our", "you", "your"}
)
STOP_TOKENS: Final = PRONOUNS | frozenset(
    {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "dame", "lord", "lady", "herr", "frau", "sra",
     "srta", "mme", "mlle", "mgr", "ing", "dott", "pan", "pani", "rev", "capt", "col", "sgt", "lt", "hon", "doc",
     "sr", "hr", "fr", "med", "sig", "dipl", "univ", "habil", "señor", "senor", "señora", "senora", "monsieur",
     "madame", "mademoiselle", "sri", "shri", "smt", "van", "von", "der", "den", "des", "del", "della", "dela",
     "bin", "ibn", "bint", "abu", "the", "and", "und", "jnr", "snr", "esq", "phd", "md", "jr", "ii", "iii", "iv"}
)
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
WORD_EDGE_PUNCTUATION: Final = ".,;:'’\"`()"
# Scripts that write a name's parts without a space between them, so a part is found inside the whole by substring.
UNSPACED_SCRIPTS: Final = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI")
# Two name parts fuse when at most this many spaces (no line break, no punctuation) separate them.
MAX_FUSE_GAP: Final = 3
INLINE_SPACE: Final = " \t   　"


@dataclass(frozen=True)
class NameMention:
    """One name in a document: its text (fused parts joined by a space), its name tokens, and a single part's slot."""

    value: str
    tokens: frozenset[str]
    slot: str | None = None


def part_slot(source_label: object) -> str | None:
    """The slot of a span that annotates one part of a name, from its source label; None for a whole name."""
    label = str(source_label or "").casefold()
    slots = PART_SLOT_BY_SOURCE_LABEL.items()
    return next((slot for suffix, slot in slots if label == suffix or label.endswith(f"_{suffix}")), None)


def names_a_person(source_label: object) -> bool:
    """Whether a name key can name a person: Privasis' `initiative_name` or `facility_2_name` cannot."""
    return NON_PERSON_KEY_TOKENS.isdisjoint(SOURCE_LABEL_SPLIT_RE.split(str(source_label or "").casefold()))


def name_tokens(value: str) -> frozenset[str]:
    """The tokens names are compared by: casefolded letter runs with Latin diacritics folded, minus titles,
    particles, pronouns and one-letter initials (a single character of a script without case, `王`, stays)."""
    folded = strip_diacritics(unicodedata.normalize("NFKC", value)).casefold()
    # Combining marks stay inside the token, so a Devanagari or Thai name is not split at its vowel signs.
    runs = "".join(c if c.isalpha() or unicodedata.category(c).startswith("M") else " " for c in folded).split()
    return frozenset(run for run in runs if run not in STOP_TOKENS and (len(run) > 1 or run.upper() == run.lower()))


def _unspaced(token: str) -> bool:
    return all(unicodedata.name(char, "").startswith(UNSPACED_SCRIPTS) for char in token if char.isalpha())


def tokens_contained(small: frozenset[str], large: frozenset[str]) -> bool:
    """Whether every token of `small` is in `large`; a token of an unspaced script may sit inside a larger one."""
    return all(token in large or (_unspaced(token) and any(token in other for other in large)) for token in small)


def _phrase(text: str) -> bool:
    """Whether `text` holds two or more all-lower-case words that are no name particle."""
    words = [word.strip(WORD_EDGE_PUNCTUATION) for word in text.split()]
    letters = [[char for char in word if char.isalpha()] for word in words if word.casefold() not in NAME_PARTICLES]
    return sum(bool(chars) and all(char.islower() for char in chars) for chars in letters) > 1


def name_values(value: str) -> tuple[str, ...]:
    """The names a `PERSON_NAME` value holds (usually one), per the rules at `NOT_A_NAME_RE` and `NAME_PARTICLES`.

    A phrase is cut at its commas and brackets and keeps the parts that are no phrase (`my husband, Marek Kowalski`);
    a value that is no phrase stays whole (`Dubois, Marc`), a lower-case handle too (`lucas.devries` in a REDACT chat).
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


def _mention(value: str, slot: str | None = None) -> NameMention:
    return NameMention(value=value, tokens=name_tokens(value), slot=slot)


def _flush(run: Sequence[tuple[Mapping[str, object], str]]) -> list[NameMention]:
    """A run of adjacent parts fuses into one whole name only when it holds two different slots: two adjacent given
    names (`Karen Sarah`) may be two people."""
    slots = [part_slot(span.get("source_label")) for span, _ in run]
    if len(run) > 1 and len(set(slots)) > 1:
        return [_mention(" ".join(value for _, value in run))]
    return [_mention(value, slot) for (_, value), slot in zip(run, slots)]


def name_mentions(spans: Iterable[Mapping[str, object]], text: str) -> list[NameMention]:
    """The names the document's `PERSON_NAME` spans hold, as mentions in text order, adjacent parts fused; a span
    holding several names gives each as a whole name."""
    spans = sorted(
        (span for span in spans if span.get("label") == NAME_LABEL and names_a_person(span.get("source_label"))),
        key=lambda span: (_offsets(span) is None, (_offsets(span) or (0, 0))[0]),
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
            mentions.extend(map(_mention, values))
    mentions.extend(_flush(run))
    return mentions


def count_persons(mentions: Sequence[NameMention]) -> int:
    """The fewest people the name mentions allow: whole names left after containment, plus the fullest part slot."""
    slots_by_tokens: dict[frozenset[str], set[str | None]] = defaultdict(set)
    for mention in mentions:
        slots_by_tokens[mention.tokens].add(mention.slot)
    # Largest first, so a mention is only ever absorbed by a larger one; of two spellings that contain each other
    # (possible by substring), the longer is kept.
    kept: list[frozenset[str]] = []
    for tokens in sorted(slots_by_tokens, key=lambda tokens: (-sum(map(len, tokens)), -len(tokens), sorted(tokens))):
        if not any(tokens_contained(tokens, other) for other in kept):
            kept.append(tokens)
    # A group with a whole name is one person; a group of single parts counts in its first slot.
    groups = [slots_by_tokens[tokens] for tokens in kept]
    part_slots = Counter(min(map(str, slots)) for slots in groups if None not in slots)
    return sum(None in slots for slots in groups) + max(part_slots.values(), default=0)


def _in_latest_century(parsed: date) -> date | None:
    """`parsed` with its two-digit year moved to the latest century that does not put it after `REFERENCE_DATE`."""
    century = REFERENCE_DATE.year - REFERENCE_DATE.year % 100
    for year in (century + parsed.year % 100, century - 100 + parsed.year % 100):
        try:
            candidate = parsed.replace(year=year)
        except ValueError:
            # 29 February of a two-digit year that is a leap year in one century only.
            continue
        if candidate <= REFERENCE_DATE:
            return candidate
    return None


@cache
def _calendar_day(value: str, language: str | None) -> date | None:
    """The day `value` names under the first date format that parses it, else `dateparser`'s strict reading. A
    two-digit year (`29.07.64`) is the latest one not after `REFERENCE_DATE`, as birth dates need (`%y` reads 2064)."""
    text = ORDINAL_RE.sub("", value.strip())
    for date_format in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, date_format).date()  # noqa: DTZ007 - a calendar day, no clock time
        except ValueError:
            continue
        return _in_latest_century(parsed) if "%y" in date_format else parsed
    import dateparser

    languages = [language.split("_", 1)[0].lower()] if language else None
    try:
        reading = dateparser.parse(text, languages=languages, settings={"STRICT_PARSING": True})
    except ValueError:
        # A language dateparser does not ship: the value is read as unparseable rather than guessed at.
        return None
    day = reading.date() if reading else None
    if day is not None and day > REFERENCE_DATE and FOUR_DIGIT_RE.search(text) is None:
        return _in_latest_century(day)
    return day


def _birthdate_key(value: str, language: str | None) -> str:
    """The ISO day a birthdate names, '' when it names none between `MIN_BIRTH_YEAR` and `REFERENCE_DATE`: the date
    reader turns a national ID into a day in 2093. A year-first triple it cannot read (`1985년 3월 15일`) is read
    directly."""
    day = _calendar_day(value, language)
    if day is None:
        groups = DIGITS_RE.findall(value)
        if len(groups) != 3 or len(groups[0]) != 4:
            return ""
        try:
            day = date(*map(int, groups))
        except ValueError:
            return ""
    return day.isoformat() if MIN_BIRTH_YEAR <= day.year and day <= REFERENCE_DATE else ""


@lru_cache(maxsize=65536)
def _canonical(value: str, kind: str) -> str:
    """The spelling-free form of a value of `kind`: `415-555-0100` and `(415) 555 0100` are one phone."""
    text = value.strip(" \t\r\n,;:()[]{}<>-")
    if kind == "EMAIL":
        # The address under an `[at]` / `(dot)` obfuscation, the spaces around its `@` and `.` removed. Without the
        # tokens it stays as it is: `ada @ x . org` stays malformed.
        recovered = DOT_TOKEN_RE.sub(".", AT_TOKEN_RE.sub("@", text))
        return (text if recovered == text else SPACED_SEPARATOR_RE.sub(r"\1", recovered).strip()).casefold()
    if kind == "PHONE":
        # The strip above takes the `(` of a `(212) 555-0123` area code; it is put back.
        unbalanced = text.count(")") == text.count("(") + 1 and not text.startswith("(")
        try:
            # Any NANP member: `is_valid_number` finds the member country from the area code.
            number = phonenumbers.parse(f"({text}" if unbalanced else text, "US")
        except phonenumbers.NumberParseException:
            return "".join(DIGITS_RE.findall(text))
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
    if kind == "CREDIT_CARD":
        return "".join(DIGITS_RE.findall(text))
    if kind in ("IPV4", "IPV6"):
        try:
            return ipaddress.ip_address(text.split("%", 1)[0]).compressed
        except ValueError:
            return text.casefold()
    return "".join(ALNUM_RE.findall(text)).casefold()


def identity_key(label: str, value: str, language: str | None = None) -> str:
    """A gold value in the spelling-free form its distinct count is taken over, '' when it is no such value.

    A birthdate must name a calendar day in the document's language (Privasis files ages, e-mails and `DOB` under it),
    an e-mail a personal local part (not `hr-team@`), a username one word (Privasis files names and pronouns under it).
    """
    value = value.strip()
    if not value:
        return ""
    if label == "DOB":
        return _birthdate_key(value, language)
    if label == "USERNAME" and (any(char.isspace() for char in value) or value.casefold() in PRONOUNS):
        return ""
    key = _canonical(value, label)
    if label == "EMAIL":
        local, at, _ = key.rpartition("@")
        tokens = [token for token in LOCAL_PART_SPLIT_RE.split(local) if token]
        role_account = bool(tokens) and all(token in ROLE_LOCAL_PARTS or token.isdigit() for token in tokens)
        return key if at and local and not role_account else ""
    return key


def fold_value(value: str) -> str:
    """A value's letters and digits, NFKC-normalized, Latin diacritics folded and casefolded: `Bahnhofstraße 47`
    and `bahnhofstrasse 47` are one value."""
    folded = strip_diacritics(unicodedata.normalize("NFKC", value)).casefold()
    return "".join(char for char in folded if char.isalnum())


def other_field_key(field: str, value: str, source_label: object = None) -> str:
    """A quasi-identifier or address value in the form its distinct count is taken over, '' when none: a sex class, an
    age from 1 to `MAX_AGE` (Privasis files dates and IDs under age keys), a postcode with a digit; no unit designator,
    state, county, free location or field name (`Destination Country`)."""
    source = str(source_label or "").casefold()
    if (field == ADDRESS_KIND and source in NON_ADDRESS_SOURCE_LABELS) or (
        field == CITY_KIND and source.endswith(NON_CITY_SOURCE_SUFFIXES)
    ):
        return ""
    if field == AGE_KIND:
        groups = DIGITS_RE.findall(value)
        age = int(groups[0]) if len(groups) == 1 else 0
        return str(age) if 0 < age <= MAX_AGE else ""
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


def distinct_values(kind: str, keys: Iterable[str]) -> int:
    """How many different values one kind's keys name in a document: a key inside a longer one is that value
    (`WHOLE_VALUE_KINDS` aside), and a country code counts once with the country it abbreviates."""
    unique = sorted(set(keys), key=lambda key: (-len(key), key))
    if kind in WHOLE_VALUE_KINDS:
        return len(unique)
    if kind == COUNTRY_KIND:
        # A code that abbreviates a spelled-out country of the document, or a longer code (`us` and `usa`), is
        # dropped: it may stand for that country, and the fewest countries are counted.
        names = [key for key in unique if len(key) > COUNTRY_CODE_LENGTH]
        codes = [key for key in unique if len(key) <= COUNTRY_CODE_LENGTH]
        unique = names + [code for code in codes if not any(_abbreviates(code, name) for name in names)
                          and not any(other != code and other.startswith(code) for other in codes)]
    kept: list[str] = []
    for key in unique:
        if not (len(key) >= MIN_CONTAINED_KEY and any(key in other for other in kept)):
            kept.append(key)
    return len(kept)
