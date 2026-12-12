"""Gretel synthetic financial documents -> template rows: upstream character spans, conflicts resolved first.

`gretelai/synthetic_pii_finance_multilingual` (Apache-2.0) holds LLM-written financial documents (SWIFT and MT940
messages, CSV exports, contracts, tickets) in seven languages, with character spans for 29 labels. The spans are mostly
exact, but three defects recur (train split, 50,346 rows):
- a span past the end of the text (98 rows);
- a span that cuts a word or carries whitespace / markup at its edge, i.e. a shifted row (`'artyId>\n'` as a company,
  `'m Vergleich'` as a name; 1,115 rows, mostly SWIFT / MT940 / CSV);
- nested or crossing spans (1,951 rows), above all a name annotated twice, with and without its honorific.
A row with a span of the first two kinds is rejected: its offsets cannot be trusted. Nesting is resolved (a container
of the same label gives way to its core, so `Herr <FULL_NAME>` keeps the honorific; a different label keeps the
container, so a surname inside a full name is not split off), and a row still holding crossing spans is rejected.

The labels are noisy too (v3 build of 2026-10-10: a quarter of the rows hold one implausible span). A span whose value
cannot be of its type is dropped and its text stays verbatim: dates without a digit (`today`, `de laatste jaren`, 24 %
of DATE), names and organisations without a capital (`ge eller ta emot mutor`), field labels and blanks as values
(`[Phone Number]`, `Date of Birth`, `BBAN`, `[email protected]`). Conversely a value is often annotated once only, so
as in the v3 Privasis build its other mentions are masked too: every spelling of a number (`respelling_hits`) and
every whole-word repeat of a name, e-mail, username or address. Event dates and organisations are not propagated.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from .openpii import RawSpan, merge_name_parts
from .privasis import MATCH_FOLD, respelling_hits
from .render import Slot, TemplateRow, render
from .types import (
    ACCOUNT_NUMBER,
    ADDRESS,
    CREDIT_CARD,
    DATE,
    DOB,
    DRIVER_LICENSE,
    EMAIL,
    FULL_NAME,
    GENERIC_ID,
    GIVEN_NAME,
    IBAN,
    KEPT_API_KEY,
    KEPT_CVV,
    KEPT_DATE_TIME,
    KEPT_GEO_COORDINATES,
    KEPT_IP_ADDRESS,
    KEPT_PASSWORD,
    KEPT_PIN,
    KEPT_RANK,
    KEPT_ROUTING_NUMBER,
    KEPT_SWIFT_BIC,
    KEPT_TIME,
    MERGED_NAME_LABEL,
    NATIONAL_ID,
    ORGANIZATION,
    PASSPORT,
    PHONE,
    RANK_BY_TYPE,
    RESPELLED_PLACEHOLDER_TYPES,
    SURNAME,
    USERNAME,
)

SOURCE_GRETEL_FINANCE = "gretel_finance"
SCRIPT = "Latn"
PERSONA = 0
ID_COLUMN = "index"
TEXT_COLUMN = "generated_text"
SPANS_COLUMN = "pii_spans"
LANGUAGE_COLUMN = "language"
COLUMNS = (ID_COLUMN, TEXT_COLUMN, SPANS_COLUMN, LANGUAGE_COLUMN, "document_type")

REJECT_NO_TEXT = "no_text"
REJECT_BAD_OFFSETS = "bad_offsets"
REJECT_MISALIGNED = "misaligned_span"
REJECT_OVERLAP = "overlap"

# Upstream language names (French is spelled `France`) -> ISO 639-1, as OpenPII rows carry them.
LANGUAGE_CODE_BY_NAME: Mapping[str, str] = MappingProxyType(
    {"English": "en", "France": "fr", "French": "fr", "German": "de", "Spanish": "es", "Italian": "it",
     "Dutch": "nl", "Swedish": "sv"}
)
# Gretel labels whose value is a person's PII in the template vocabulary. `name` is a whole name as a rule; the
# rare `first_name` / `last_name` pairs fuse into FULL_NAME when adjacent.
TYPE_BY_GRETEL_LABEL: Mapping[str, str] = MappingProxyType(
    {
        "name": FULL_NAME,
        "first_name": GIVEN_NAME,
        "last_name": SURNAME,
        "street_address": ADDRESS,
        "email": EMAIL,
        "phone_number": PHONE,
        "date": DATE,
        "date_of_birth": DOB,
        "ssn": NATIONAL_ID,
        "passport_number": PASSPORT,
        "driver_license_number": DRIVER_LICENSE,
        "credit_card_number": CREDIT_CARD,
        "iban": IBAN,
        "bban": ACCOUNT_NUMBER,
        "customer_id": GENERIC_ID,
        "employee_id": GENERIC_ID,
        "user_name": USERNAME,
        "company": ORGANIZATION,
    }
)
# Labels that name no person in the scored taxonomy: kept verbatim under a label.
KEPT_LABEL_BY_GRETEL_LABEL: Mapping[str, str] = MappingProxyType(
    {
        "time": KEPT_TIME,
        "date_time": KEPT_DATE_TIME,
        "swift_bic_code": KEPT_SWIFT_BIC,
        "bank_routing_number": KEPT_ROUTING_NUMBER,
        "credit_card_security_code": KEPT_CVV,
        "account_pin": KEPT_PIN,
        "password": KEPT_PASSWORD,
        "api_key": KEPT_API_KEY,
        "ipv4": KEPT_IP_ADDRESS,
        "ipv6": KEPT_IP_ADDRESS,
        "local_latlng": KEPT_GEO_COORDINATES,
    }
)
GRETEL_GIVEN_LABELS = frozenset({"first_name"})
GRETEL_SURNAME_LABELS = frozenset({"last_name"})
UNKNOWN_LABEL_PREFIX = "GRETEL_"
# Same-range spans keep the label that ranks first: a mapped type by `RANK_BY_TYPE` (types outside it next), then
# kept labels, then unknown ones.
UNRANKED_TYPE_RANK = len(RANK_BY_TYPE)
UNKNOWN_LABEL_RANK = KEPT_RANK + 1

# `TemplateRow.extra` keys: per type, the upstream spans dropped as implausible and the spans added for repeats.
DROPPED_EXTRA = "dropped_by_type"
ADDED_EXTRA = "added_by_type"
NAME_TYPES = frozenset({FULL_NAME, GIVEN_NAME, SURNAME})
DATE_TYPES = frozenset({DATE, DOB})
# Types whose value needs a digit (identifiers, bank and card numbers); a phone needs at least seven.
NUMBER_TYPES = frozenset({CREDIT_CARD, IBAN, ACCOUNT_NUMBER, NATIONAL_ID, PASSPORT, DRIVER_LICENSE, GENERIC_ID})
MIN_PHONE_DIGITS = 7
# Brackets and runs of underscores mark a form field or a fill-in placeholder, not a value.
FIELD_MARK_RE = re.compile(r"[\[\]{}<>]|_{3,}")
# Whole-word repeats of these are masked too; numbers go through `respelling_hits` instead.
REPEATED_TYPES = frozenset({FULL_NAME, GIVEN_NAME, SURNAME, EMAIL, USERNAME, ADDRESS})
MIN_REPEAT_LENGTH = 3


def plausible(type_name: str, value: str) -> bool:
    """Whether `value` can be a value of `type_name` at all; anything else is a label error."""
    digits = sum(char.isdigit() for char in value)
    marked = FIELD_MARK_RE.search(value) is not None
    if type_name in DATE_TYPES:
        return digits > 0
    if type_name in NAME_TYPES:
        return not marked and digits == 0 and any(char.isupper() for char in value)
    if type_name == ORGANIZATION:
        return not marked and any(char.isupper() for char in value)
    if type_name == PHONE:
        return digits >= MIN_PHONE_DIGITS
    if type_name == EMAIL:
        return "@" in value and not marked
    if type_name in NUMBER_TYPES:
        return digits > 0
    if type_name == ADDRESS:
        return not marked and (digits > 0 or len(value.split()) >= 2)
    if type_name == USERNAME:
        return not marked
    return True


def _type_of(label: str) -> str | None:
    return FULL_NAME if label == MERGED_NAME_LABEL else TYPE_BY_GRETEL_LABEL.get(label)


def _repeat_hits(text: str, value: str, claimed: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    hits = []
    for match in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text):
        if not any(match.start() < end and start < match.end() for start, end in claimed):
            hits.append(match.span())
    return hits


def propagate(text: str, spans: Sequence[RawSpan]) -> list[RawSpan]:
    """`spans` plus every other mention of their values: respellings of numbers, whole-word repeats of the rest.

    Longer values claim first, so a full name's repeat is not split into its parts.
    """
    view = text.translate(MATCH_FOLD)
    claimed = [(span.start, span.end) for span in spans]
    added: list[RawSpan] = []
    for span in sorted(spans, key=lambda s: (s.start - s.end, s.start)):
        type_name = _type_of(span.label)
        value = text[span.start:span.end]
        if type_name in RESPELLED_PLACEHOLDER_TYPES:
            hits = respelling_hits(view, value, type_name, claimed)
        elif type_name in REPEATED_TYPES and len(value) >= MIN_REPEAT_LENGTH:
            hits = _repeat_hits(text, value, claimed)
        else:
            continue
        for start, end in hits:
            added.append(RawSpan(start=start, end=end, label=span.label, persona=span.persona))
            claimed.append((start, end))
    return sorted([*spans, *added], key=lambda s: s.start)


def label_rank(label: str) -> int:
    type_name = TYPE_BY_GRETEL_LABEL.get(label)
    if type_name is not None:
        return RANK_BY_TYPE.get(type_name, UNRANKED_TYPE_RANK)
    return KEPT_RANK if label in KEPT_LABEL_BY_GRETEL_LABEL else UNKNOWN_LABEL_RANK


def on_word_border(text: str, start: int, end: int) -> bool:
    """A span that starts and ends at word borders and carries no whitespace at its edges."""
    value = text[start:end]
    if not value or value != value.strip():
        return False
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() and value[0].isalnum()) and not (after.isalnum() and value[-1].isalnum())


def resolve_conflicts(spans: Sequence[RawSpan]) -> list[RawSpan] | str:
    """One span per range and no nesting, in text order, or `REJECT_OVERLAP` when two spans still cross.

    A container gives way to a nested span of its own label (the core without honorific or tail) and absorbs nested
    spans of other labels.
    """
    by_range: dict[tuple[int, int], RawSpan] = {}
    for span in spans:
        current = by_range.get((span.start, span.end))
        if current is None or (label_rank(span.label), span.label) < (label_rank(current.label), current.label):
            by_range[(span.start, span.end)] = span
    unique = sorted(by_range.values(), key=lambda s: (s.start, -s.end))
    dropped: set[int] = set()
    for i, outer in enumerate(unique):
        for j, inner in enumerate(unique):
            if i != j and outer.start <= inner.start and inner.end <= outer.end:
                dropped.add(i if outer.label == inner.label else j)
    resolved = [span for index, span in enumerate(unique) if index not in dropped]
    if any(later.start < earlier.end for earlier, later in zip(resolved, resolved[1:])):
        return REJECT_OVERLAP
    return resolved


def _slot_for(span: RawSpan) -> Slot:
    if span.label == MERGED_NAME_LABEL:
        return Slot(start=span.start, end=span.end, type=FULL_NAME, source_label=span.label, persona=span.persona)
    type_name = TYPE_BY_GRETEL_LABEL.get(span.label)
    if type_name is not None:
        return Slot(start=span.start, end=span.end, type=type_name, source_label=span.label, persona=span.persona)
    kept_label = KEPT_LABEL_BY_GRETEL_LABEL.get(span.label, f"{UNKNOWN_LABEL_PREFIX}{span.label.upper()}")
    return Slot(start=span.start, end=span.end, type=kept_label, source_label=span.label, persona=span.persona,
                kept=True)


def templatize_gretel(row: Mapping[str, object], row_idx: int) -> TemplateRow | str:
    """One upstream row to a template row, or a rejection code when its spans cannot be trusted."""
    text = row.get(TEXT_COLUMN)
    if not isinstance(text, str) or not text.strip():
        return REJECT_NO_TEXT
    raw = row.get(SPANS_COLUMN)
    entries = json.loads(raw) if isinstance(raw, str) else list(raw or ())  # type: ignore[call-overload]
    spans = [RawSpan(start=int(e["start"]), end=int(e["end"]), label=str(e["label"]), persona=PERSONA)
             for e in entries]
    if any(not 0 <= span.start < span.end <= len(text) for span in spans):
        return REJECT_BAD_OFFSETS
    if not all(on_word_border(text, span.start, span.end) for span in spans):
        return REJECT_MISALIGNED
    resolved = resolve_conflicts(spans)
    if isinstance(resolved, str):
        return resolved
    dropped: Counter[str] = Counter()
    kept_spans: list[RawSpan] = []
    for span in resolved:
        type_name = _type_of(span.label)
        if type_name is not None and not plausible(type_name, text[span.start:span.end]):
            dropped[type_name] += 1
        else:
            kept_spans.append(span)
    with_repeats = propagate(text, kept_spans)
    added = Counter(_type_of(span.label) or span.label for span in with_repeats) - Counter(
        _type_of(span.label) or span.label for span in kept_spans)
    merged = merge_name_parts(text, with_repeats, given_labels=GRETEL_GIVEN_LABELS,
                              surname_labels=GRETEL_SURNAME_LABELS)
    rendered = render(text, [_slot_for(span) for span in merged])
    language = str(row.get(LANGUAGE_COLUMN) or "")
    return TemplateRow(
        source=SOURCE_GRETEL_FINANCE,
        source_id=str(row.get(ID_COLUMN, row_idx)),
        row_idx=row_idx,
        language=LANGUAGE_CODE_BY_NAME.get(language, language),
        script=SCRIPT,
        template=rendered.template,
        spans=rendered.spans,
        kept_pii=rendered.kept_pii,
        extra={DROPPED_EXTRA: dict(dropped), ADDED_EXTRA: dict(added)},
    )
