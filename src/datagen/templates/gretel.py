"""Gretel synthetic financial documents -> template rows: upstream character spans, conflicts resolved first.

`gretelai/synthetic_pii_finance_multilingual` (Apache-2.0) holds LLM-written financial documents (SWIFT and MT940
messages, CSV exports, contracts, tickets) in seven languages, with character spans for 29 labels. Three defects recur
(train split, 50,346 rows): a span past the end of the text (98 rows); a span that cuts a word or carries whitespace /
markup at its edge, i.e. a shifted row (`'artyId>\n'` as a company; 1,115 rows, mostly SWIFT / MT940 / CSV); nested or
crossing spans (1,951 rows), above all a name annotated with and without its honorific. A row with a span of the first
two kinds is rejected: its offsets cannot be trusted. Nesting is resolved (a container of the same label gives way to
its core, so `Herr <FULL_NAME>` keeps the honorific; a different label keeps the container, so a surname inside a full
name is not split off), and a row still holding crossing spans is rejected.

The labels are noisy too (v3 build of 2026-10-10: a quarter of the rows hold one implausible span). A span whose value
cannot be of its type is dropped and its text stays verbatim: dates without a digit (`today`, 24 % of DATE), names and
organizations without a capital, field labels and blanks as values (`[Phone Number]`, `BBAN`). Conversely a value is
often annotated once only, so as in the v3 Privasis build its other mentions are masked too: every spelling of a
number (`respelling_hits`) and every whole-word repeat of a name, e-mail, username or address. Event dates and
organizations are not propagated.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from . import types as tt
from .render import RawSpan, TemplateRow, render_spans
from .spellings import MATCH_FOLD, respelling_hits

SOURCE_GRETEL_FINANCE = "gretel_finance"
COLUMNS = ("index", "generated_text", "pii_spans", "language", "document_type")
REJECT_OVERLAP = "overlap"

# Upstream language names (French is spelled `France`) -> ISO 639-1, as OpenPII rows carry them.
LANGUAGE_CODE_BY_NAME: Mapping[str, str] = MappingProxyType({
    "English": "en", "France": "fr", "French": "fr", "German": "de", "Spanish": "es", "Italian": "it", "Dutch": "nl",
    "Swedish": "sv",
})
# Gretel labels whose value is a person's PII in the template vocabulary. `name` is a whole name as a rule; the rare
# `first_name` / `last_name` pairs fuse into FULL_NAME when adjacent.
TYPE_BY_GRETEL_LABEL: Mapping[str, str] = MappingProxyType({
    "name": tt.FULL_NAME, "first_name": tt.GIVEN_NAME, "last_name": tt.SURNAME, "street_address": tt.ADDRESS,
    "email": tt.EMAIL, "phone_number": tt.PHONE, "date": tt.DATE, "date_of_birth": tt.DOB, "ssn": tt.NATIONAL_ID,
    "passport_number": tt.PASSPORT, "driver_license_number": tt.DRIVER_LICENSE, "credit_card_number": tt.CREDIT_CARD,
    "iban": tt.IBAN, "bban": tt.ACCOUNT_NUMBER, "customer_id": tt.GENERIC_ID, "employee_id": tt.GENERIC_ID,
    "user_name": tt.USERNAME, "company": tt.ORGANIZATION,
})
# Labels that name no person in the scored taxonomy (bank identifiers, card codes, secrets, times): kept verbatim
# under a label, as OpenPII spells it where it has one.
KEPT_LABEL_BY_GRETEL_LABEL: Mapping[str, str] = MappingProxyType({
    "time": "TIME", "date_time": "DATE_TIME", "swift_bic_code": "SWIFT_BIC", "bank_routing_number": "ROUTING_NUMBER",
    "credit_card_security_code": "CVV", "account_pin": "PIN", "password": "PASSWORD", "api_key": "API_KEY",
    "ipv4": tt.KEPT_IP_ADDRESS, "ipv6": tt.KEPT_IP_ADDRESS, "local_latlng": "GEO_COORDINATES",
})
UNKNOWN_LABEL_PREFIX = "GRETEL_"
# Same-range spans keep the label that ranks first: a mapped type by `RANK_BY_TYPE` (types outside it next), then
# kept labels, then unknown ones.
UNRANKED_TYPE_RANK = len(tt.RANK_BY_TYPE)
UNKNOWN_LABEL_RANK = tt.KEPT_RANK + 1
# `TemplateRow.extra` keys: per type, the upstream spans dropped as implausible and the spans added for repeats.
DROPPED_EXTRA = "dropped_by_type"
ADDED_EXTRA = "added_by_type"
# Types whose value needs a digit (identifiers, bank and card numbers); a phone needs at least seven.
NUMBER_TYPES = frozenset({tt.CREDIT_CARD, tt.IBAN, tt.ACCOUNT_NUMBER, tt.NATIONAL_ID, tt.PASSPORT, tt.DRIVER_LICENSE,
                          tt.GENERIC_ID})
MIN_PHONE_DIGITS = 7
# Brackets and runs of underscores mark a form field or a fill-in placeholder, not a value.
FIELD_MARK_RE = re.compile(r"[\[\]{}<>]|_{3,}")
# Whole-word repeats of these are masked too; numbers go through `respelling_hits` instead.
REPEATED_TYPES = frozenset({tt.FULL_NAME, tt.GIVEN_NAME, tt.SURNAME, tt.EMAIL, tt.USERNAME, tt.ADDRESS})
MIN_REPEAT_LENGTH = 3


def plausible(type_name: str, value: str) -> bool:
    """Whether `value` can be a value of `type_name` at all; anything else is a label error."""
    digits = sum(char.isdigit() for char in value)
    marked = FIELD_MARK_RE.search(value) is not None
    if type_name in tt.DATE_TYPE_SET or type_name in NUMBER_TYPES:
        return digits > 0
    if type_name in tt.NAME_TYPE_SET:
        return not marked and digits == 0 and any(char.isupper() for char in value)
    if type_name == tt.ORGANIZATION:
        return not marked and any(char.isupper() for char in value)
    if type_name == tt.PHONE:
        return digits >= MIN_PHONE_DIGITS
    if type_name == tt.EMAIL:
        return "@" in value and not marked
    if type_name == tt.ADDRESS:
        return not marked and (digits > 0 or len(value.split()) >= 2)
    return not marked if type_name == tt.USERNAME else True


def _type_of(label: str) -> str | None:
    return tt.FULL_NAME if label == tt.MERGED_NAME_LABEL else TYPE_BY_GRETEL_LABEL.get(label)


def propagate(text: str, spans: Sequence[RawSpan]) -> list[RawSpan]:
    """`spans` plus every other mention of their values: respellings of numbers, whole-word repeats of the rest.
    Longer values claim first, so a full name's repeat is not split into its parts."""
    view = text.translate(MATCH_FOLD)
    claimed = [(span.start, span.end) for span in spans]
    added: list[RawSpan] = []
    for span in sorted(spans, key=lambda s: (s.start - s.end, s.start)):
        type_name = _type_of(span.label)
        value = text[span.start:span.end]
        if type_name in tt.RESPELLED_PLACEHOLDER_TYPES:
            hits = respelling_hits(view, value, type_name, claimed)
        elif type_name in REPEATED_TYPES and len(value) >= MIN_REPEAT_LENGTH:
            hits = [match.span() for match in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text)
                    if not any(match.start() < end and start < match.end() for start, end in claimed)]
        else:
            continue
        for start, end in hits:
            added.append(RawSpan(start, end, span.label, span.persona))
            claimed.append((start, end))
    return sorted([*spans, *added], key=lambda s: s.start)


def label_rank(label: str) -> int:
    type_name = TYPE_BY_GRETEL_LABEL.get(label)
    if type_name is not None:
        return tt.RANK_BY_TYPE.get(type_name, UNRANKED_TYPE_RANK)
    return tt.KEPT_RANK if label in KEPT_LABEL_BY_GRETEL_LABEL else UNKNOWN_LABEL_RANK


def on_word_border(text: str, start: int, end: int) -> bool:
    """A span that starts and ends at word borders and carries no whitespace at its edges."""
    value = text[start:end]
    if not value or value != value.strip():
        return False
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() and value[0].isalnum()) and not (after.isalnum() and value[-1].isalnum())


def resolve_conflicts(spans: Sequence[RawSpan]) -> list[RawSpan] | str:
    """One span per range and no nesting, in text order, or `REJECT_OVERLAP` when two spans still cross. A container
    gives way to a nested span of its own label (the core without honorific or tail) and absorbs other labels."""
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


def slot_kind(label: str) -> tuple[str, bool]:
    """`(type, False)` of a mapped label; `(kept label, True)` of any other, an unknown one under its own name."""
    if label in TYPE_BY_GRETEL_LABEL:
        return TYPE_BY_GRETEL_LABEL[label], False
    return KEPT_LABEL_BY_GRETEL_LABEL.get(label, f"{UNKNOWN_LABEL_PREFIX}{label.upper()}"), True


def templatize_gretel(row: Mapping[str, object], row_idx: int) -> TemplateRow | str:
    """One upstream row to a template row, or a rejection code when its spans cannot be trusted."""
    text = row.get("generated_text")
    if not isinstance(text, str) or not text.strip():
        return "no_text"
    raw = row.get("pii_spans")
    entries = json.loads(raw) if isinstance(raw, str) else list(raw or ())  # type: ignore[call-overload]
    spans = [RawSpan(int(e["start"]), int(e["end"]), str(e["label"]), 0) for e in entries]
    if any(not 0 <= span.start < span.end <= len(text) for span in spans):
        return "bad_offsets"
    if not all(on_word_border(text, span.start, span.end) for span in spans):
        return "misaligned_span"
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
    added = (Counter(_type_of(span.label) or span.label for span in with_repeats)
             - Counter(_type_of(span.label) or span.label for span in kept_spans))
    rendered = render_spans(text, with_repeats, slot_kind, given_labels=frozenset({"first_name"}),
                            surname_labels=frozenset({"last_name"}))
    language = str(row.get("language") or "")
    return TemplateRow(SOURCE_GRETEL_FINANCE, str(row.get("index", row_idx)), row_idx,
                       LANGUAGE_CODE_BY_NAME.get(language, language), "Latn", **rendered,
                       extra={DROPPED_EXTRA: dict(dropped), ADDED_EXTRA: dict(added)})
