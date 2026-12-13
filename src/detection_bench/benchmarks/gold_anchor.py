"""Re-anchor every gold span to the PII value inside its annotated range.

The external benchmarks annotate sloppily: Privasis-Zero files ``At 60`` or ``a 78-year-old devotee`` under AGE and
``Mrs. Vernida Chikowore`` under PERSON_NAME, REDACT keeps the honorific (``Dr. med. Stefan Weiß``), the unit
(``31 añ``) or a trailing full stop (``1987.06.23.``), pii-masking-300k leaves a blank inside a phone span. The
``value`` field is always exactly ``text[start:end]``, so it carries no independent information. A scrubber only ever
edits the value proper, so on the aligned track such a span can never be fully covered and on the value track it
vanishes as soon as the surrounding word is touched. `anchor_record_spans` derives the value from the annotated span
text per kind and moves the offsets onto it.

Two stages. Structured kinds (`EXTRACTOR_BY_LABEL`) take the best regex match inside the span: the bare number for
AGE, a formatted date for DOB / DATE (else the bare number, since Privasis files ``His age (82)`` under
`date_of_birth`), an address for EMAIL, and so on. A structured cut has to pass `_cut_ok`: it never splits a token
(``May/46``, ``1977-03-11T00:00:00``, ``katherinel@mabe92@gmail.com`` stay whole) and, AGE aside, never leaves a
digit behind outside a parenthesis (``2024-01-15 08:34:22`` and ``+420 224 431 111, kl. 5423`` stay whole, since
the leftover is a time or an extension). Every other kind, and a structured span whose extractor finds nothing, is
trimmed at the edges: outer whitespace, unbalanced brackets and quotes, a trailing full stop that is not part of an
abbreviation or a number, then leading honorifics (names) or leading function words (phrase and number kinds only,
`LEAD_WORD_LABELS`; identifiers keep their letter codes). The value is only ever searched for **inside** the annotated
span, so re-anchoring can never move a span onto another mention. Unannotated repeat occurrences of a value stay
unannotated by decision.

A span can also lose its gold status here: one that annotates a partial disclosure rather than the identifier
(`annotates_partial_disclosure`), or something that is not personal data at all (`gold_sensitivity.annotates_non_pii`:
a bare house number, a state, an incomplete birthdate, a free-text place), moves into the record's
``ignore_spans``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from ..common.value_patterns import (
    CREDITCARD_DIGIT_RANGE,
    MAX_AGE_VALUE,
    MAX_PHONE_DIGITS,
    MIN_PHONE_DIGITS,
)
from .gold_label import LABEL_KEY, RELABELLED, relabel_record
from .gold_prefix import END_KEY, SPANS_KEY, START_KEY, VALUE_KEY, strip_record_prefixes
from .gold_sensitivity import NON_PII, annotates_non_pii

# Change classes of `anchor_record`, per gold label: whether the offsets moved, and (structured kinds only) whether
# the kind's extractor found nothing in the span (a DOB that reads ``two weeks ago``); `RELABELLED` (keyed by the
# new label) counts the spans whose label the current taxonomy re-derived from `source_label` (`gold_label`).
# `RETIRED` (a partial disclosure) and `NON_PII` (`gold_sensitivity`) count the spans sent to ``ignore_spans``.
UNCHANGED = "unchanged"
MOVED = "moved"
UNEXTRACTED = "unextracted"
RETIRED = "retired"
ANCHOR_CHANGES = (UNCHANGED, MOVED, UNEXTRACTED, RETIRED, NON_PII, RELABELLED)
AnchorChanges = Counter[tuple[str, str]]

AGE = "AGE"
DOB = "DOB"
DATE = "DATE"
EMAIL = "EMAIL"
PHONE = "PHONE"
URL = "URL"
SSN = "SSN"
CREDIT_CARD = "CREDIT_CARD"
IPV4 = "IPV4"
PERSON_NAME = "PERSON_NAME"
# The only kinds whose leading function words are cut: phrases and numbers, never identifiers (a licence plate
# ``AM 5321 J`` or a national id ``AM 12345678901`` starts with a letter code that collides with English), never
# names or places (`The Hague`, `Rue de la Paix`), never times (`a quarter to four`) or Privasis' `OTHER_*` buckets.
LEAD_WORD_LABELS = frozenset({AGE, DOB, DATE, EMAIL, PHONE, URL, "GENDER", "SEX"})
# Kinds whose extractor hit may sit right after an ordinary word that is part of the value (``eliadal
# bara@outlook.com``, ``https://bluecrossblue shield.com``): the words in front of the hit must be function or field
# words for the cut to stand.
WORD_GUARDED_LABELS = frozenset({EMAIL, URL})
# Digits left over after a structured cut mean the remainder was part of the value (a time behind a date, a phone
# extension, a second number), unless they sit in a parenthesis (``1957-03-12 (Age 55)``). Not AGE: its value is
# the number by decision, whatever surrounds it.
DIGIT_FREE_REMAINDER_LABELS = frozenset({DOB, DATE, EMAIL, PHONE, URL, SSN, CREDIT_CARD, IPV4})
# Free-form secrets whose every character may be part of the value: outer whitespace only.
NO_TRIM_LABELS = frozenset(
    {"PASSWORD", "PASS", "SECRET", "API_KEY", "HTTP_COOKIE", "COOKIE", "PIN", "FREE_TEXT", "USERNAME", "UNCHECKABLE"}
)

# A 1-3 digit run that is not a piece of a longer number or of a date (``1957-03-12``: neither ``03`` nor ``12``).
AGE_RE = re.compile(r"(?<!\d[./-])(?<!\d)\d{1,3}(?!\d)(?![./-]\d)")
_MONTH = r"[^\W\d_]{3,12}\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
# `shapes.DATE_RE` without its bare ``\d{8}`` / ``\d{4}`` fallbacks, which are too loose under `search`.
DATE_RE = re.compile(
    rf"(?<!\d)\d{{4}}[./-]\d{{1,2}}[./-]\d{{1,2}}(?!\d)|(?<!\d)\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}(?!\d)"
    rf"|(?<!\d){_DAY}\.?\s+{_MONTH},?\s+\d{{2,4}}(?!\d)"
    rf"|(?<![^\W\d_]){_MONTH}\s+{_DAY},?\s+\d{{2,4}}(?!\d)"
    rf"|(?<![^\W\d_]){_MONTH}\s+\d{{4}}(?!\d)",
    re.IGNORECASE,
)
# The local part may be quoted (``"beatriz..mendes"@example.pt``); `_extract_email` drops a quote left unclosed.
EMAIL_RE = re.compile(r"[\w.+'’\"-]+@[\w-]+(?:\.[\w-]+)+")
# `shapes.PHONE_RE` plus a bracketed area code (``(408) 392-8715``) and the slash of ``20/967-3214``.
PHONE_RE = re.compile(r"(?:\+\s?)?(?:\(\+?\d{1,4}\)\s?)?\d[\d ()./-]{5,}\d(?:\s*(?:x|ext\.?)\s*\d{1,6})?", re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"'“”‘’]+|[\w-]+(?:\.[\w-]+)+(?:/[^\s<>\"'“”‘’]*)?", re.IGNORECASE)
URL_TLD_RE = re.compile(r"\.[A-Za-z]{2,}(?:[/:?#]|$)")
URL_TRAIL = ".,;:!?)]}"
SSN_RE = re.compile(r"(?<!\d)(?:\d{3}-\d{2}-\d{4}|\d{3} \d{2} \d{4}|\d{9})(?!\d)")
# The whole digit-group run, so a 20-digit string is not cut down to a 16-digit card.
CREDIT_CARD_RE = re.compile(r"(?<![ -]\d)(?<!\d)\d(?:[ -]?\d){11,18}(?!\d)(?![ -]\d)")
IPV4_RE = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
DIGIT_RE = re.compile(r"\d")
# A digit, or what REDACT's partial disclosures put in its place (``+45 96 30 14 XX``, ``03 456 78 **``).
DIGIT_OR_MASK_RE = re.compile(r"[\d*#]|X{2,}")
PARENTHESISED_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# A DOB / DATE span without a formatted date yields its bare number only next to an age cue (``His age (82)``,
# ``I am now 77 years old``), never a day without its year (``26 mars``, ``20 mar``).
AGE_CUE_RE = re.compile(
    r"\b(?:age|aged|years?|yrs?|old|y\.?o\.?|anos|años|jahre?|ans|лет|года?|ετών|tuổi|yaş(?:ında)?|umur|tahun|lat|"
    r"rok[yu]?|let|vuotta|år|jaar|anni)\b|[歳岁세]",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[^\W\d_]{2,}")
MAX_IPV4_OCTET = 255

# An extractor returns the `(start, end)` of the value inside the span text, or None.
Extractor = Callable[[str], tuple[int, int] | None]

# Edge characters that are never part of a value. Brackets and guillemets go by balance, the full stop by
# abbreviation; a single quote only when it is paired (``'Makhotso'``) or opens a capitalised word, since Dutch
# keeps ``'s-Hertogenbosch`` and ``'t Harde``; a double quote when unpaired or wrapping the whole value; asterisks
# only as a clean markdown pair (``**TechNova**``), since REDACT's partial disclosures read ``***.456.789-**``; the
# colon stays for IPv6 (``...:abcd::``).
EDGE_PUNCT = frozenset(",;!?")
SINGLE_QUOTES = frozenset("'‘’")
DOUBLE_QUOTE = '"'
EMPHASIS = "**"
CLOSE_BY_OPEN: Mapping[str, str] = MappingProxyType({"(": ")", "[": "]", "{": "}", "«": "»", "“": "”"})
OPEN_BY_CLOSE: Mapping[str, str] = MappingProxyType({close: open_ for open_, close in CLOSE_BY_OPEN.items()})
# A trailing full stop stays when the last token is one of these (case-insensitive), a single letter, dotted, or a
# number: Hungarian house numbers and dates end that way (``utca 17. 3/2.``, ``1978. május 23.``).
ABBREVIATIONS = frozenset(
    {"inc", "ltd", "llc", "co", "corp", "jr", "sr", "gmbh", "mbh", "ag", "sa", "nv", "bv", "plc", "pty", "ltda",
     "srl", "spa", "kg", "oy", "oyj", "ab", "as", "asa", "aps", "st", "mt", "ft", "no", "esq", "phd", "md", "iii",
     "ii", "iv", "dr", "mr", "mrs", "ms", "prof", "mgr", "ing", "hr", "fr", "sig", "kft", "zrt", "nyrt", "bt", "spol",
     "sro", "doo", "ooo", "se", "sas", "sarl", "eurl", "sl", "bhd", "sdn", "pte", "pvt", "lp", "llp", "cia", "cie",
     "snc", "ug", "ohg", "gbr", "ev", "uab", "sia", "zoo", "ltée", "lda", "ets", "etc", "jun", "sen", "hon", "şti",
     "sti", "kumpp", "üniv", "univ", "bros", "dept", "assoc", "intl", "natl", "govt", "str", "rd", "ln", "ave",
     "blvd", "hwy", "pl", "sq", "ct", "apt", "ste", "bldg", "em", "th", "tv", "mv", "mah", "cad", "sk", "sok", "bulv",
     "jl", "jend", "gg", "kel", "kec", "обл", "ул", "пр", "г", "д", "р-н", "ш", "пл"}
)
NUMERIC_TOKEN_RE = re.compile(r"[\d/.-]+")
# Leading tokens cut off a PERSON_NAME (case-insensitive, an optional trailing dot). The dotted set is ambiguous
# without its dot (``Sr`` may be a suffix, ``Fr`` an initial) and is cut only when written ``Sr.``.
HONORIFICS = frozenset(
    {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "dame", "lord", "lady", "herr", "frau", "sra",
     "srta", "mme", "mlle", "mgr", "ing", "dott", "pan", "pani", "rev", "capt", "col", "sgt", "lt", "hon", "doc"}
)
DOTTED_HONORIFICS = frozenset({"sr", "hr", "fr", "med", "sig", "dipl", "univ", "habil"})
# Leading function words cut off the `LEAD_WORD_LABELS` (``At 60``, ``a date of birth of``).
LEAD_WORDS = frozenset(
    {"at", "a", "an", "the", "as", "in", "on", "of", "is", "am", "was", "now", "i", "he", "she", "my", "his", "her",
     "aged", "age", "born", "approx", "approximately", "about", "around", "to", "from", "by", "for", "with", "and",
     "or", "it", "its", "this", "that", "are", "be", "been", "being", "date", "birth", "dob", "currently", "turned",
     "turning", "who", "we", "they", "you"}
)
# Field words that may stand in front of an e-mail or URL hit without being part of it (`my email x@y.z`).
LABEL_WORDS = frozenset(
    {"email", "e-mail", "mail", "address", "phone", "tel", "telephone", "mobile", "cell", "fax", "number", "contact",
     "via", "call", "website", "site", "web", "url", "link", "page", "profile", "handle", "id", "reach", "reached",
     "me", "us", "write", "visit", "see", "online", "personal", "work", "home", "office", "primary", "secondary",
     "alternate", "alternative", "official", "public", "private", "internal", "external", "company", "business"}
)
TOKEN_TRAIL = ".,:;"


def _digit_count(text: str) -> int:
    return len(DIGIT_RE.findall(text))


def _first(pattern: re.Pattern[str], bound: Callable[[str], bool] | None = None) -> Extractor:
    """An extractor returning the first match of `pattern` that passes `bound`."""

    def extract(text: str) -> tuple[int, int] | None:
        return next((m.span() for m in pattern.finditer(text) if bound is None or bound(m.group())), None)

    return extract


def _longest(pattern: re.Pattern[str], bound: Callable[[str], bool] | None = None) -> Extractor:
    """An extractor returning the longest match of `pattern` that passes `bound`, the earliest among ties."""

    def extract(text: str) -> tuple[int, int] | None:
        hits = [m.span() for m in pattern.finditer(text) if bound is None or bound(m.group())]
        return max(hits, key=lambda span: span[1] - span[0]) if hits else None

    return extract


def _chain(*extractors: Extractor) -> Extractor:
    """The first extractor's hit, else the next one's: a DOB span that only holds an age yields the age."""

    def extract(text: str) -> tuple[int, int] | None:
        return next((hit for extractor in extractors if (hit := extractor(text)) is not None), None)

    return extract


def _age_bound(candidate: str) -> bool:
    return int(candidate) <= MAX_AGE_VALUE


def _phone_bound(candidate: str) -> bool:
    return MIN_PHONE_DIGITS <= _digit_count(candidate) <= MAX_PHONE_DIGITS


def _card_bound(candidate: str) -> bool:
    low, high = CREDITCARD_DIGIT_RANGE
    return low <= _digit_count(candidate) <= high


def _ipv4_bound(candidate: str) -> bool:
    return all(int(part) <= MAX_IPV4_OCTET for part in candidate.split("."))


def _extract_age_in_date(text: str) -> tuple[int, int] | None:
    """The bare number of a DOB / DATE span that holds an age rather than a date, else None."""
    hit = _first(AGE_RE, _age_bound)(text)
    if hit is None:
        return None
    remainder = f"{text[: hit[0]]} {text[hit[1] :]}"
    return hit if AGE_CUE_RE.search(remainder) is not None or WORD_RE.search(remainder) is None else None


def _extract_email(text: str) -> tuple[int, int] | None:
    hit = _longest(EMAIL_RE)(text)
    if hit is None:
        return None
    start, end = hit
    local = text[start : text.index("@", start)]
    if local.startswith(DOUBLE_QUOTE) and DOUBLE_QUOTE not in local[1:]:
        start += 1
    return start, end


def _extract_url(text: str) -> tuple[int, int] | None:
    hits = []
    for m in URL_RE.finditer(text):
        hit = m.group().rstrip(URL_TRAIL)
        if URL_TLD_RE.search(hit) is not None:
            hits.append((m.start(), m.start() + len(hit)))
    return max(hits, key=lambda span: span[1] - span[0]) if hits else None


EXTRACTOR_BY_LABEL: Mapping[str, Extractor] = MappingProxyType(
    {
        AGE: _first(AGE_RE, _age_bound),
        DOB: _chain(_longest(DATE_RE), _extract_age_in_date),
        DATE: _chain(_longest(DATE_RE), _extract_age_in_date),
        EMAIL: _extract_email,
        PHONE: _longest(PHONE_RE, _phone_bound),
        URL: _extract_url,
        SSN: _first(SSN_RE),
        CREDIT_CARD: _longest(CREDIT_CARD_RE, _card_bound),
        IPV4: _first(IPV4_RE, _ipv4_bound),
    }
)


# Kinds whose span is gold only when the whole identifier stands inside it. REDACT annotates the bank's own
# redaction under CREDIT_CARD -- ``HDFC ****4829``, ``末尾4829``, ``Visa ending 4821``, a bare ``4821`` -- and says so
# itself: ``disclosure_form`` is ``partial`` for 1,611 of its 1,984 card spans against 373 ``complete``. Four digits
# are not a card number to any detector, so scoring them charges every scrubber for a task the row does not mean to
# measure (PII-RADAR 0.048 on the partial spans against 0.863 on the complete ones, 0.201 pooled). The rule reads the
# value rather than the benchmark's metadata, so it also retires the 49 prose and last-four card spans of
# Nemotron-PII. Phones are deliberately absent: a masked tail (``+45 96 30 14 XX``) still carries most of its digits.
FULL_VALUE_LABELS = frozenset({CREDIT_CARD})
IGNORE_SPANS_KEY = "ignore_spans"
# REDACT also spells a few cards with OCR lookalikes (``4l32-8l76-5l49-0023``). The test folds them back so a full
# number is not read as a truncated one; only the yes/no test sees the folded value, never the span or a cut of it.
DIGIT_LOOKALIKES = str.maketrans({"l": "1", "I": "1", "O": "0"})


def annotates_partial_disclosure(label: str, value: str) -> bool:
    """Whether the gold span holds a partial disclosure (``**** 4821``) instead of the identifier itself."""
    extractor = EXTRACTOR_BY_LABEL[label] if label in FULL_VALUE_LABELS else None
    return extractor is not None and extractor(value.translate(DIGIT_LOOKALIKES)) is None


# --- Structured cuts --------------------------------------------------------------------------------------


def _same_token_before(value: str, start: int) -> str:
    """The characters of the whitespace token the hit starts in that precede the hit; '' when it opens a token."""
    prefix = value[:start]
    if not prefix or prefix[-1].isspace():
        return ""
    return prefix.rsplit(None, 1)[-1]


def _same_token_after(value: str, end: int) -> str:
    """The characters of the whitespace token the hit ends in that follow the hit; '' when it closes a token."""
    suffix = value[end:]
    if not suffix or suffix[0].isspace():
        return ""
    return suffix.split(None, 1)[0]


def _only_edge_chars(chars: str, extra: str = "") -> bool:
    return all(
        c in EDGE_PUNCT or c in SINGLE_QUOTES or c == DOUBLE_QUOTE or c in CLOSE_BY_OPEN or c in OPEN_BY_CLOSE or c in extra
        for c in chars
    )


def _remainder_has_digits(value: str, start: int, end: int) -> bool:
    remainder = PARENTHESISED_RE.sub(" ", f"{value[:start]} {value[end:]}")
    return DIGIT_OR_MASK_RE.search(remainder) is not None


def _words_in_front_ok(prefix: str) -> bool:
    """Whether every word before a word-guarded hit is a function or field word, or the prefix is a `Label:`."""
    stripped = prefix.rstrip()
    if not stripped or stripped[-1] in CLOSE_BY_OPEN or stripped[-1] in EDGE_PUNCT or stripped[-1] in SINGLE_QUOTES:
        return True
    if stripped.endswith((":", "：", DOUBLE_QUOTE)):
        return True
    strip_chars = "".join(EDGE_PUNCT) + TOKEN_TRAIL + "".join(SINGLE_QUOTES) + DOUBLE_QUOTE
    tokens = [token.casefold().strip(strip_chars) for token in stripped.split()]
    return all(not token or token in LEAD_WORDS or token in LABEL_WORDS for token in tokens)


def _cut_ok(label: str, value: str, start: int, end: int) -> bool:
    """Whether a structured hit at `[start, end)` may replace the span (see the module docstring).

    What is cut off inside the hit's own token must be edge punctuation (``(dr.janedoe@mail.org)``,
    ``1987.06.23.``), never letters or digits; AGE alone may cut a hyphenated unit off its number (``78-year-old``).
    """
    if not _only_edge_chars(_same_token_before(value, start)):
        return False
    after = _same_token_after(value, end)
    if label == AGE:
        return not after or not after[0].isalnum()
    if not _only_edge_chars(after, extra="."):
        return False
    if label in DIGIT_FREE_REMAINDER_LABELS and _remainder_has_digits(value, start, end):
        return False
    return label not in WORD_GUARDED_LABELS or _words_in_front_ok(value[:start])


# --- Edge trimming ------------------------------------------------------------------------------------------


def _is_abbreviation(token: str) -> bool:
    """Whether a whitespace token ending in one full stop keeps it: ``Inc.``, ``J.``, ``A.Ş.``, ``Jr.``, ``17.``."""
    body = token[:-1]
    return len(body) <= 1 or "." in body or body.casefold() in ABBREVIATIONS or NUMERIC_TOKEN_RE.fullmatch(body) is not None


def _strip_edges_once(text: str) -> str:
    """One edge cut: outer whitespace, then a markdown pair, a stray quote / comma / unbalanced bracket, a spare full stop."""
    text = text.strip()
    if not text:
        return text
    head, tail = text[0], text[-1]
    inner = text[len(EMPHASIS) : -len(EMPHASIS)]
    if len(text) > 2 * len(EMPHASIS) and text.startswith(EMPHASIS) and text.endswith(EMPHASIS) and "*" not in inner:
        return inner
    if head in EDGE_PUNCT or (head in CLOSE_BY_OPEN and CLOSE_BY_OPEN[head] not in text):
        return text[1:]
    if head in SINGLE_QUOTES and (tail in SINGLE_QUOTES or (len(text) > 1 and (text[1].isupper() or text[1].isdigit()))):
        return text[1:]
    # A double quote that closes inside the value (``"Edebiyat ve Yankıları" (Literature ...)``) is part of it.
    if head == DOUBLE_QUOTE and (DOUBLE_QUOTE not in text[1:] or tail == DOUBLE_QUOTE):
        return text[1:]
    if tail == DOUBLE_QUOTE and DOUBLE_QUOTE not in text[:-1]:
        return text[:-1]
    if tail in SINGLE_QUOTES and (head in SINGLE_QUOTES or not any(c in SINGLE_QUOTES for c in text[:-1])):
        return text[:-1]
    if tail in EDGE_PUNCT or (tail in OPEN_BY_CLOSE and OPEN_BY_CLOSE[tail] not in text):
        return text[:-1]
    if text.endswith("..") or (tail == "." and not _is_abbreviation(text.split()[-1])):
        return text[:-1]
    return text


def _strip_lead_token_once(text: str, label: str) -> str:
    """The text without its first token when that token is an honorific (names) or a function word (phrase kinds)."""
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        return text
    token = parts[0].casefold()
    bare = token.rstrip(TOKEN_TRAIL)
    if label == PERSON_NAME:
        cut = bare in HONORIFICS or (token.endswith(".") and bare in DOTTED_HONORIFICS)
    elif label in LEAD_WORD_LABELS:
        cut = bare in LEAD_WORDS
    else:
        cut = False
    return parts[1] if cut else text


def _trim(text: str, label: str) -> str:
    """Edge cuts and lead-token cuts to a fixed point; the text as given when no letter or digit would remain."""
    if label in NO_TRIM_LABELS:
        return text.strip() or text
    trimmed = text
    while True:
        once = _strip_lead_token_once(_strip_edges_once(trimmed), label)
        if once == trimmed:
            break
        trimmed = once
    return trimmed if any(c.isalnum() for c in trimmed) else text


# --- Public API ---------------------------------------------------------------------------------------------


def extract_value(label: str, span_text: str) -> tuple[str, bool]:
    """`(value, extracted)`: the PII value inside the annotated span text, and whether a kind extractor found it.

    The value is always a substring of `span_text`; it is `span_text` itself when nothing can be cut.
    """
    extractor = EXTRACTOR_BY_LABEL.get(label)
    if extractor is not None:
        hit = extractor(span_text)
        if hit is not None and _cut_ok(label, span_text, *hit):
            return span_text[hit[0] : hit[1]], True
    return _trim(span_text, label), False


def anchor_span(span: Mapping[str, object]) -> tuple[Mapping[str, object], bool, bool]:
    """`(span, moved, unextracted)`: the span re-anchored onto its value, or the span itself when nothing moved.

    `unextracted` is set for a structured kind whose extractor found nothing, whether or not the trim then moved it.
    """
    value = str(span.get(VALUE_KEY) or "")
    label = str(span.get(LABEL_KEY) or "")
    if not value or span.get(START_KEY) is None:
        return span, False, False
    core, extracted = extract_value(label, value)
    unextracted = label in EXTRACTOR_BY_LABEL and not extracted
    if core == value:
        return span, False, unextracted
    start = int(span[START_KEY]) + value.find(core)  # type: ignore[call-overload]
    return {**span, START_KEY: start, END_KEY: start + len(core), VALUE_KEY: core}, True, unextracted


def _span_key(span: Mapping[str, object]) -> tuple[int, int, str]:
    return int(span.get(START_KEY) or 0), int(span.get(END_KEY) or 0), str(span.get(LABEL_KEY) or "")  # type: ignore[call-overload]


def anchor_record(record: Mapping[str, object], benchmark: str) -> tuple[Mapping[str, object], AnchorChanges]:
    """`(record, changes)`: the record with every gold span re-anchored, and the change counts per `(label, change)`.

    Every span's label is first re-derived from its `source_label` (`gold_label`), then the Privasis label prefix is
    stripped (`gold_prefix`) and a move is judged against the record as annotated. A partial disclosure is retired
    before anchoring, a span that is not personal data (`gold_sensitivity`) after it, since that rule reads the
    value the scrubber is judged on; both join ``ignore_spans``. Spans are re-sorted by offsets and two spans that
    collapsed onto the same `(start, end, label)` count once. The record itself comes back when nothing changed.
    """
    relabelled, changes = relabel_record(record, benchmark)
    prefixed = strip_record_prefixes(relabelled, benchmark)
    spans: Sequence[Mapping[str, object]] = prefixed.get(SPANS_KEY) or ()  # type: ignore[assignment]
    if not spans:
        return prefixed, changes
    anchored: list[Mapping[str, object]] = []
    retired: list[Mapping[str, object]] = []
    seen: set[tuple[int, int, str]] = set()
    # The relabelling and the prefix strip map spans one to one, so the relabelled span is the move's reference.
    for original, span in zip(relabelled.get(SPANS_KEY) or (), spans):  # type: ignore[call-overload]
        label = str(span.get(LABEL_KEY) or "")
        if annotates_partial_disclosure(label, str(span.get(VALUE_KEY) or "")):
            changes[(label, RETIRED)] += 1
            retired.append(span)
            continue
        new, _, unextracted = anchor_span(span)
        if annotates_non_pii(new, benchmark):
            changes[(label, NON_PII)] += 1
            retired.append(new)
            continue
        changes[(label, MOVED if _span_key(new) != _span_key(original) else UNCHANGED)] += 1
        if unextracted:
            changes[(label, UNEXTRACTED)] += 1
        if new.get(START_KEY) is not None and new.get(END_KEY) is not None:
            key = _span_key(new)
            if key in seen:
                continue
            seen.add(key)
        anchored.append(new)
    anchored.sort(key=_span_key)
    if retired:
        # A retired span joins `ignore_spans` rather than vanishing: it leaves the recall denominator, and a
        # scrubber that masks ``**** 4821`` or ``ENG`` anyway is charged no false positive for it.
        ignored = [*(prefixed.get(IGNORE_SPANS_KEY) or ()), *retired]  # type: ignore[misc]
        return {**prefixed, SPANS_KEY: anchored, IGNORE_SPANS_KEY: ignored}, changes
    if len(anchored) == len(spans) and all(new is old for new, old in zip(anchored, spans)):
        return prefixed, changes
    return {**prefixed, SPANS_KEY: anchored}, changes


def anchor_record_spans(record: Mapping[str, object], benchmark: str) -> Mapping[str, object]:
    """The record with every gold span re-anchored onto its value (see `anchor_record`)."""
    return anchor_record(record, benchmark)[0]
