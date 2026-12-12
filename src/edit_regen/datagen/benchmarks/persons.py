"""People per benchmark document, counted from the gold spans alone.

ReGen rewrites a document from ONE sampled profile -- one per piece of up to 8,192 tokens, one value per field -- and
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
  compared in `regen_conditioning.canonical` form): the K a set of one-value-per-field profiles needs so that no two
  distinct gold values have to share a surrogate. A person with a work and a private e-mail needs two as well.
- *Fields* (`FIELD_GROUPS`): the same distinct counts for every profile field the gold annotates, the
  quasi-identifiers and the address included (`OTHER_FIELDS`), read field by field instead of as whole profiles. A
  design that gives K values only to the first field groups (the names, then the e-mail, then the phone and IDs, then
  the address) and one to every other field covers a document when no other field holds two values
  (`design_need`); `needed_group` is the last group a document needs extended.

`load_frames` caches one row per document as parquet; `summary`, `kind_frame`, `coverage`, `field_frame` and
`design_coverage` aggregate it, and `distribution_figure`, `coverage_figure`, `needs_figure` and `design_figure` draw
it.

Trimmed copy for regen_train's `src/edit_regen/datagen`: only the counting rules `datagen.templates` imports
(`count_persons`, `distinct_values`, `name_mentions`, `identity_key`, `fold_value`, ...) and what they use are kept,
verbatim, from pii_masker's `src/benchmarks/persons.py` (commit 0cecc09). The frames, tables and figures named above
read the scrubber benchmark and are not ported.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Final

from ..common.text import strip_diacritics
from .gold_anchor import DOTTED_HONORIFICS, HONORIFICS
from .regen_conditioning import canonical
from .structural_checks import REFERENCE_DATE, calendar_day
from .units import NAME_STOP_TOKENS, ROLE_LOCAL_PARTS

# Bump when a counting rule or a column changes; every cached table is then rebuilt.
PERSONS_VERSION: Final = 2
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
# pii-masking-300k's `SECADDRESS` (`Apt 42`, `Barracks 527`) is a unit designator ReGen copies, no profile address.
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

    `regen_conditioning.canonical` folds the spelling: `415-555-0100` and `(415) 555 0100` are one phone. A birthdate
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
