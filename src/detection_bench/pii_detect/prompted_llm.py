"""Prompted general-purpose LLMs as PII scrubbers: the shared prompt, the answer parser and the span matcher.

One call returns every distinct PII value of a document with its type and a fictitious replacement. The masker
output masks every occurrence of each value as ``[MASKED_<LABEL>]``, so every other character is copied verbatim
and placeholder replay is exact; ``commands/derive_llm_surrogates`` later swaps the replacements in to build the
``<tag>_replace`` rewriter twin with an ``llm_replacements`` ledger. ShinrAI's answer (surrogate text plus an
audit footer, one line per replaced occurrence) is parsed into the same ledger shape here too.

Torch-free on purpose: the benchmark eval's worker processes import it.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from .base import PIIDetection, replacements_column
from .masking_utils import mask_text_with_kept_detections

PROMPT_VERSION = "pii-json-v1"

# The categories the prompt names, in prompt order, and the existing mask labels they are written under (every
# label is a key of `benchmarks.labels.GT_KIND_BY_MASK_LABEL`, so no new label enters the eval vocabulary).
MASK_LABEL_BY_TYPE: Mapping[str, str] = MappingProxyType(
    {
        "NAME": "PERSON",
        "EMAIL": "EMAIL_ADDRESS",
        "PHONE": "PHONE_NUMBER",
        "ADDRESS": "LOCATION",
        "CITY": "LOCATION",
        "POSTAL_CODE": "ZIP_CODE",
        "DATE_OF_BIRTH": "DATE_OF_BIRTH",
        "CREDIT_CARD": "CREDIT_CARD",
        "BANK_ACCOUNT": "ACCOUNT_NUMBER",
        "SSN": "SSN",
        "NATIONAL_ID": "NATIONAL_ID",
        "PASSPORT": "US_PASSPORT",
        "DRIVER_LICENSE": "DRIVERS_LICENSE",
        "TAX_ID": "US_ITIN",
        "IP_ADDRESS": "IP_ADDRESS",
    }
)
ENTITY_TYPES = tuple(MASK_LABEL_BY_TYPE)
# An off-list type (only possible where the schema is not enforced) is still masked, untyped.
UNKNOWN_LABEL = "UNKNOWN"
MASK_LABELS = frozenset({*MASK_LABEL_BY_TYPE.values(), UNKNOWN_LABEL})
# A guard against a looping list; the longest benchmark documents carry well under a hundred distinct values.
MAX_ENTITIES = 300
# A one-character "value" would mask every standalone occurrence of that character.
MIN_ENTITY_CHARS = 2

SYSTEM_PROMPT = """You are a privacy system that finds personally identifiable information (PII) in a document.

Return every distinct PII value that belongs to one of these types:
- NAME: a person's name (full name, first name, surname or nickname of a person)
- EMAIL: an email address
- PHONE: a phone or fax number
- ADDRESS: a street address or part of one (street, house number, building, apartment)
- CITY: a city, town or village where a person lives, works or was born
- POSTAL_CODE: a postal or ZIP code
- DATE_OF_BIRTH: a person's date of birth (no other dates)
- CREDIT_CARD: a payment card number
- BANK_ACCOUNT: a bank account number or IBAN
- SSN: a social security number
- NATIONAL_ID: a national identity card or personal identification number
- PASSPORT: a passport number
- DRIVER_LICENSE: a driver's licence number
- TAX_ID: a tax identification number
- IP_ADDRESS: an IPv4 or IPv6 address

Rules:
- Copy each value exactly as it is written in the document: same characters, case, spacing, punctuation and \
script. Do not translate, normalise or reformat it.
- List each distinct value once, even if it occurs several times.
- Do not return other dates, ages, organisations, job titles, countries, states, nationalities or URLs.
- For every value give a realistic fictitious replacement of the same type and format, in the same language and \
script, that differs from the original. The same value always gets the same replacement.
- If the document contains no such PII, return {"entities": []}.

Answer with one JSON object and nothing else:
{"entities": [{"text": "<value as written>", "type": "<TYPE>", "replacement": "<fictitious value>"}]}"""

# The prompt ablation: the same task, rules and answer format without the eval-aligned guideline (the type list,
# its definitions and the exclusion rule), so the model decides what counts as PII and names each type itself.
# Off-list type names are masked untyped (`UNKNOWN`); mask coverage scores intervals, not labels.
GENERIC_PROMPT_VERSION = "pii-json-generic-v1"
GENERIC_SYSTEM_PROMPT = """You are a privacy system that finds personally identifiable information (PII) in a document.

Return every distinct PII value in the document, with a short label for its type.

Rules:
- Copy each value exactly as it is written in the document: same characters, case, spacing, punctuation and \
script. Do not translate, normalise or reformat it.
- List each distinct value once, even if it occurs several times.
- For every value give a realistic fictitious replacement of the same type and format, in the same language and \
script, that differs from the original. The same value always gets the same replacement.
- If the document contains no PII, return {"entities": []}.

Answer with one JSON object and nothing else:
{"entities": [{"text": "<value as written>", "type": "<type>", "replacement": "<fictitious value>"}]}"""


def _entities_schema_json(type_schema: Mapping[str, object]) -> str:
    """The answer schema as JSON text, with `type_schema` constraining each entity's `type`."""
    return json.dumps(
        {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "maxItems": MAX_ENTITIES,
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "type": dict(type_schema),
                            "replacement": {"type": "string"},
                        },
                        "required": ["text", "type", "replacement"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["entities"],
            "additionalProperties": False,
        }
    )


# JSON text keeps the constants immutable; `entities_schema()` hands out a fresh dict. The shared schema must stay
# byte-identical: it is part of every cached Blablador request key.
ENTITIES_SCHEMA_JSON = _entities_schema_json({"type": "string", "enum": list(ENTITY_TYPES)})
GENERIC_ENTITIES_SCHEMA_JSON = _entities_schema_json({"type": "string"})


def entities_schema() -> dict[str, object]:
    """A fresh copy of the JSON schema the answers follow (vLLM structured outputs, API `response_format`)."""
    return json.loads(ENTITIES_SCHEMA_JSON)


def generic_entities_schema() -> dict[str, object]:
    """A fresh copy of the ablation's answer schema: the same shape with a free-form `type`."""
    return json.loads(GENERIC_ENTITIES_SCHEMA_JSON)


# Side columns of the masker files. None of them is a `benchmarks.selection.LEDGERS` name, so the masker files stay
# on the placeholder-replay route; `REPLACEMENTS_COLUMN` is the ledger of the twins and of ShinrAI.
STATUS_COLUMN = "llm_status"
ENTITIES_COLUMN = "llm_entities"
SPANS_COLUMN = "llm_spans"
UNMATCHED_COLUMN = "llm_unmatched"
MODEL_COLUMN = "llm_model"
REPLACEMENTS_COLUMN = "llm_replacements"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# Gemma 4's thought channel, `<|channel>thought ... <channel|>`.
_CHANNEL_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")
_WHITESPACE_RE = re.compile(r"\s+")
# Scripts that do not separate words with spaces; a word-boundary guard would reject every in-sentence match there.
_UNSPACED_RANGES = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x1780, 0x17FF),  # Khmer
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3130, 0x318F),  # Hangul compatibility Jamo
    (0x31F0, 0x31FF),  # Katakana extensions
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF66, 0xFF9F),  # halfwidth Katakana
    (0x20000, 0x323AF),  # CJK extensions B-H
)


class LlmStatus(str, Enum):
    """Outcome of one document, written next to the scrubbed text so failure rates are measurable."""

    OK = "ok"
    NO_PII = "no_pii"
    EMPTY = "empty"
    PARSE_ERROR = "parse_error"
    TRUNCATED = "truncated"
    PROMPT_TOO_LONG = "prompt_too_long"
    API_ERROR = "api_error"
    # ShinrAI only: the answer carried no audit footer, or its ledger does not reproduce the returned body.
    NO_FOOTER = "no_footer"
    BODY_MISMATCH = "body_mismatch"


@dataclass(frozen=True)
class Entity:
    """One PII value as the model returned it."""

    text: str
    type: str
    replacement: str

    def as_json(self) -> dict[str, str]:
        return {"text": self.text, "type": self.type, "replacement": self.replacement}


@dataclass(frozen=True)
class MatchedSpan:
    """One masked occurrence: source offsets, the entity it came from and its mask label."""

    start: int
    end: int
    entity_index: int
    label: str


@dataclass(frozen=True)
class PromptedResult:
    """A masked document plus the evidence needed to audit it and to build its surrogate twin."""

    text: str
    status: LlmStatus
    entities: tuple[Entity, ...]
    spans: tuple[MatchedSpan, ...]
    unmatched: tuple[str, ...]
    model: str


def mask_label(entity_type: str) -> str:
    """The mask label a prompt type is written under; anything off-list is `UNKNOWN`."""
    return MASK_LABEL_BY_TYPE.get(entity_type.strip().upper(), UNKNOWN_LABEL)


def strip_reasoning(raw: str) -> str:
    """The answer without reasoning blocks or a Markdown fence; an unterminated `<think>` leaves nothing."""
    cleaned = _CHANNEL_RE.sub("", _THINK_RE.sub("", raw))
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return _FENCE_RE.sub("", cleaned.strip()).strip()


def _entity_from(item: object) -> Entity | None:
    if not isinstance(item, Mapping):
        return None
    text, kind, replacement = item.get("text"), item.get("type"), item.get("replacement", "")
    if not isinstance(text, str) or not isinstance(kind, str):
        return None
    return Entity(text, kind, replacement if isinstance(replacement, str) else "")


def _salvage_items(payload: str) -> list[object]:
    """The complete objects of a cut-off `entities` array, in order."""
    anchor = payload.find('"entities"')
    start = payload.find("[", max(anchor, 0))
    if start < 0:
        return []
    decoder = json.JSONDecoder()
    items: list[object] = []
    index = start + 1
    while index < len(payload):
        while index < len(payload) and payload[index] in " \t\r\n,":
            index += 1
        if index >= len(payload) or payload[index] != "{":
            break
        try:
            item, index = decoder.raw_decode(payload, index)
        except ValueError:
            break
        items.append(item)
    return items


def _decode_answer(payload: str) -> object | None:
    """The first JSON value of the answer, ignoring any prose around it; None when it does not decode."""
    starts = [index for index in (payload.find("{"), payload.find("[")) if index >= 0]
    if not starts:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(payload, min(starts))
    except ValueError:
        return None
    return value


def parse_entities(raw: str) -> tuple[tuple[Entity, ...], bool]:
    """The entities of an answer and whether it parsed as one complete JSON value.

    A cut-off answer keeps its complete objects (`False`, possibly with entities). Entities are deduplicated on
    their exact text, first occurrence wins, and capped at `MAX_ENTITIES`.
    """
    payload = strip_reasoning(raw)
    data = _decode_answer(payload)
    items: list[object]
    complete = True
    if isinstance(data, Mapping) and isinstance(data.get("entities"), list):
        items = data["entities"]
    elif isinstance(data, list):
        items = data
    else:
        complete = False
        items = _salvage_items(payload)
    entities: list[Entity] = []
    seen: set[str] = set()
    for item in items:
        entity = _entity_from(item)
        if entity is None or entity.text in seen:
            continue
        seen.add(entity.text)
        entities.append(entity)
        if len(entities) >= MAX_ENTITIES:
            break
    return tuple(entities), complete


def _unspaced(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _UNSPACED_RANGES)


def _joins_word(left: str, right: str) -> bool:
    """Whether two adjacent characters belong to one word of a space-delimited script."""
    return left.isalnum() and right.isalnum() and not _unspaced(left) and not _unspaced(right)


def _boundary_ok(text: str, start: int, end: int) -> bool:
    if start > 0 and _joins_word(text[start - 1], text[start]):
        return False
    return not (end < len(text) and _joins_word(text[end - 1], text[end]))


def _regex_occurrences(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    return [match.span() for match in pattern.finditer(text) if match.end() > match.start()]


def find_occurrences(text: str, value: str) -> list[tuple[int, int]]:
    """Every whole-word occurrence of `value`: exact first, then case-insensitive, then whitespace-flexible."""
    needle = value.strip()
    if len(needle) < MIN_ENTITY_CHARS or not any(char.isalnum() for char in needle):
        return []
    escaped = re.escape(needle)
    flexible = r"\s+".join(re.escape(part) for part in needle.split())
    for pattern in (
        re.compile(escaped),
        re.compile(escaped, re.IGNORECASE),
        re.compile(flexible, re.IGNORECASE),
    ):
        spans = [span for span in _regex_occurrences(text, pattern) if _boundary_ok(text, *span)]
        if spans:
            return spans
    return []


def mask_entities(
    text: str, entities: Sequence[Entity], detector_name: str
) -> tuple[str, tuple[MatchedSpan, ...], tuple[str, ...]]:
    """Mask every occurrence of every entity; overlaps resolve longest-first (`mask_text_with_kept_detections`).

    Returns the masked text, the kept spans in source order and the entity texts that matched nowhere.
    """
    entity_index_by_span: dict[tuple[int, int], int] = {}
    detections: list[PIIDetection] = []
    unmatched: list[str] = []
    for index, entity in enumerate(entities):
        occurrences = find_occurrences(text, entity.text)
        if not occurrences:
            unmatched.append(entity.text)
            continue
        label = mask_label(entity.type)
        for start, end in occurrences:
            if (start, end) in entity_index_by_span:
                continue
            entity_index_by_span[(start, end)] = index
            detections.append(PIIDetection(label, text[start:end], start, end, 1.0, detector_name))
    masked, kept = mask_text_with_kept_detections(text, detections)
    spans = tuple(
        MatchedSpan(d.start, d.end, entity_index_by_span[(d.start, d.end)], d.pii_type)
        for d in sorted(kept, key=lambda d: d.start)
    )
    return masked, spans, tuple(unmatched)


def resolve_completion(
    text: str, raw: str, *, truncated: bool, model: str, detector_name: str
) -> PromptedResult:
    """Turn one raw answer into the masked document; an unparseable answer fails open (text unchanged)."""
    entities, complete = parse_entities(raw)
    if not entities and not complete:
        status = LlmStatus.TRUNCATED if truncated else LlmStatus.PARSE_ERROR
        return PromptedResult(text, status, (), (), (), model)
    masked, spans, unmatched = mask_entities(text, entities, detector_name)
    if truncated or not complete:
        status = LlmStatus.TRUNCATED
    elif not entities:
        status = LlmStatus.NO_PII
    else:
        status = LlmStatus.OK
    return PromptedResult(masked, status, entities, spans, unmatched, model)


def unchanged_result(text: str, status: LlmStatus, model: str) -> PromptedResult:
    """A document handed back as is: blank, over the prompt budget or lost to the API."""
    return PromptedResult(text, status, (), (), (), model)


def side_columns(results: Sequence[PromptedResult]) -> dict[str, list[object]]:
    """The masker files' per-record side columns, JSON strings where nested to keep the Arrow schema flat."""
    return {
        STATUS_COLUMN: [result.status.value for result in results],
        ENTITIES_COLUMN: replacements_column([[e.as_json() for e in result.entities] for result in results]),
        SPANS_COLUMN: [json.dumps([[s.start, s.end, s.entity_index] for s in result.spans]) for result in results],
        UNMATCHED_COLUMN: [json.dumps(list(result.unmatched), ensure_ascii=False) for result in results],
        MODEL_COLUMN: [result.model for result in results],
    }


@dataclass(frozen=True)
class Surrogates:
    """A twin document: the rewritten text, its ledger and how many spans the model left as they were."""

    text: str
    ledger: tuple[Mapping[str, str], ...]
    unchanged_spans: int


def apply_surrogates(text: str, entities: Sequence[Entity], spans: Sequence[MatchedSpan]) -> Surrogates:
    """Swap each masked span for its entity's replacement; empty or identical replacements keep the original.

    Ledger entries follow source order and carry the exact source slice, the shape `_ordered_replay` replays;
    the spans left as they were get no entry (an identity pair would only make the replay ambiguous).
    """
    pieces: list[str] = []
    ledger: list[Mapping[str, str]] = []
    cursor = unchanged = 0
    for span in sorted(spans, key=lambda s: s.start):
        original = text[span.start : span.end]
        entity = entities[span.entity_index]
        replacement = entity.replacement
        pieces.append(text[cursor : span.start])
        if not replacement.strip() or replacement == original:
            unchanged += 1
            pieces.append(original)
        else:
            pieces.append(replacement)
            ledger.append(
                MappingProxyType(
                    {"original": original, "replacement": replacement, "tag": entity.type, "pii_type": span.label}
                )
            )
        cursor = span.end
    pieces.append(text[cursor:])
    return Surrogates("".join(pieces), tuple(ledger), unchanged)


def ledger_json(ledger: Sequence[Mapping[str, str]]) -> str:
    """One ledger as the JSON string the `llm_replacements` column holds."""
    (column,) = replacements_column([[dict(entry) for entry in ledger]])
    return column


# --- ShinrAI (Blablador `alias-anonymizer`): surrogate text plus an audit footer ----------------------------------

# Its entity types (model-card heads) onto the eval's mask labels, for the ledger's `pii_type`.
SHINRAI_LABEL_BY_TYPE: Mapping[str, str] = MappingProxyType(
    {
        "PERSON": "PERSON",
        "CITY": "LOCATION",
        "STREET": "LOCATION",
        "POSTAL_CODE": "ZIP_CODE",
        "ORG": "ORGANIZATION",
        "EMAIL": "EMAIL_ADDRESS",
        "USERNAME": "USERNAME",
        "URL": "URL",
        "PHONE": "PHONE_NUMBER",
        "ACCOUNT": "ACCOUNT_NUMBER",
        "CARD": "CREDIT_CARD",
        "WALLET": "ACCOUNT_NUMBER",
        "NATIONAL_ID": "NATIONAL_ID",
        "DOB": "DATE_OF_BIRTH",
        "NETADDR": "IP_ADDRESS",
        "SECRET": "SECRET",
        "CUSTOMER_ID": "ID_NUMBER",
    }
)
_SHINRAI_HEADER_RE = re.compile(r"^— (\d+) entit(?:y|ies) \((\d+) ms\) —$", re.MULTILINE)
_SHINRAI_LINE_RE = re.compile(
    r"^• (?P<type>[A-Z_]+): (?P<original>.*?) → (?P<replacement>.*) \((?P<source>[^,()]+), (?P<score>[0-9.]+)\)$"
)
MAX_LEDGER_ALIGNMENT_STATES = 50_000
# Blablador allows ShinrAI ten requests a minute, so consecutive documents share a request up to this many
# characters, joined by a line no PII detector reads as a value; `split_shinrai_pack` cuts the answer back apart.
SHINRAI_PACK_CHARS = 12_000
PACK_SEPARATOR = "\n\n" + "=" * 24 + "\n\n"


@dataclass(frozen=True)
class FooterEntry:
    """One audit-footer line: one replaced occurrence, in document order."""

    type: str
    original: str
    replacement: str
    source: str
    score: float

    def as_json(self) -> dict[str, object]:
        return {
            "type": self.type,
            "original": self.original,
            "replacement": self.replacement,
            "source": self.source,
            "score": self.score,
        }


@dataclass(frozen=True)
class ShinraiResult:
    """ShinrAI's rewrite of one document with its replay ledger.

    `footer` holds the audit line behind each ledger entry (same order) and `spans` the entries' source offsets;
    when the footer does not reproduce the body, `footer` keeps every parsed line for inspection and the ledger
    is empty.
    """

    text: str
    status: LlmStatus
    footer: tuple[FooterEntry, ...]
    ledger: tuple[Mapping[str, str], ...]
    model: str
    spans: tuple[tuple[int, int], ...] = ()


def _common_prefix(a: str, i: int, b: str, j: int) -> int:
    """Length of the common prefix of `a[i:]` and `b[j:]`, compared in chunks."""
    length, limit = 0, min(len(a) - i, len(b) - j)
    while length < limit:
        step = min(64, limit - length)
        if a[i + length : i + length + step] != b[j + length : j + length + step]:
            while a[i + length] == b[j + length]:
                length += 1
            return length
        length += step
    return length


def align_replacements(
    source: str, output: str, pairs: Sequence[tuple[str, str]], *, max_states: int = MAX_LEDGER_ALIGNMENT_STATES
) -> tuple[tuple[int, int, int], ...] | None:
    """Spans `(start, end, pair)` under which `output` is `source` with those spans replaced; None otherwise.

    `pairs` is a set of `(original, replacement)` substitutions in any order: each may be applied any number of
    times or not at all (ShinrAI's footer is grouped by entity, lists some values its body leaves alone and maps
    a repeated value once). Placement walks left to right from wherever `output` first departs from `source`, so
    the result is exact by construction; the pair index refers to the deduplicated changed pairs, in input order.
    """
    distinct = list(dict.fromkeys(pair for pair in pairs if pair[0] and pair[0] != pair[1]))
    states = 0
    memo: dict[tuple[int, int], tuple[tuple[int, int, int], ...] | None] = {}

    def visit(i: int, j: int) -> tuple[tuple[int, int, int], ...] | None:
        nonlocal states
        if (i, j) in memo:
            return memo[(i, j)]
        states += 1
        if states > max_states:
            raise OverflowError("replacement alignment budget exhausted")
        shared = _common_prefix(source, i, output, j)
        found: tuple[tuple[int, int, int], ...] | None = None
        if i + shared == len(source) and j + shared == len(output):
            found = ()
        else:
            candidates: list[tuple[int, int]] = []
            for index, (original, replacement) in enumerate(distinct):
                start = source.find(original, i)
                while 0 <= start <= i + shared:
                    if output.startswith(replacement, j + start - i):
                        candidates.append((start, index))
                    start = source.find(original, start + 1)
            for start, index in sorted(candidates):
                original, replacement = distinct[index]
                rest = visit(start + len(original), j + start - i + len(replacement))
                if rest is not None:
                    found = ((start, start + len(original), index), *rest)
                    break
        memo[(i, j)] = found
        return found

    try:
        return visit(0, 0)
    except (OverflowError, RecursionError):
        return None


def _distinct_changed(footer: Sequence[FooterEntry]) -> list[FooterEntry]:
    """The first footer line of every distinct changed `(original, replacement)` pair, in footer order."""
    seen: dict[tuple[str, str], FooterEntry] = {}
    for entry in footer:
        if entry.original and entry.original != entry.replacement:
            seen.setdefault((entry.original, entry.replacement), entry)
    return list(seen.values())


def parse_shinrai(source: str, content: str, model: str) -> ShinraiResult:
    """Split ShinrAI's answer into the rewritten body and a replay-checked ledger.

    The footer sits after the last `— N entities (… ms) —` line. The separating blank line is dropped and the
    source's own trailing newlines restored. The footer's substitutions are placed on the source by
    `align_replacements`, and the ledger lists the placed spans in source order, one entry per span. A body the
    footer cannot reproduce is kept (it is the system's output) under `BODY_MISMATCH`; the eval then falls back
    to a gold-blind alignment for that row.
    """
    headers = list(_SHINRAI_HEADER_RE.finditer(content))
    if not headers:
        status = LlmStatus.NO_PII if content == source else LlmStatus.NO_FOOTER
        return ShinraiResult(content, status, (), (), model)
    header = headers[-1]
    trailing = len(source) - len(source.rstrip("\n"))
    body = content[: header.start()].rstrip("\n") + "\n" * trailing
    footer = tuple(
        FooterEntry(m["type"], m["original"], m["replacement"], m["source"].strip(), float(m["score"]))
        for line in content[header.end() :].splitlines()
        if (m := _SHINRAI_LINE_RE.match(line.strip())) is not None
    )
    distinct = _distinct_changed(footer)
    placed = align_replacements(source, body, [(entry.original, entry.replacement) for entry in distinct])
    if placed is None:
        return ShinraiResult(body, LlmStatus.BODY_MISMATCH, footer, (), model)
    entries = tuple(distinct[index] for _, _, index in placed)
    ledger = tuple(_shinrai_ledger_entry(source[a:b], entry) for entry, (a, b, _) in zip(entries, placed))
    status = LlmStatus.OK if ledger else LlmStatus.NO_PII
    return ShinraiResult(body, status, entries, ledger, model, tuple((a, b) for a, b, _ in placed))


def _shinrai_ledger_entry(original: str, entry: FooterEntry) -> Mapping[str, str]:
    return MappingProxyType(
        {
            "original": original,
            "replacement": entry.replacement,
            "tag": entry.type,
            "pii_type": SHINRAI_LABEL_BY_TYPE.get(entry.type, UNKNOWN_LABEL),
        }
    )


def pack_documents(texts: Sequence[str], max_chars: int = SHINRAI_PACK_CHARS) -> list[tuple[int, ...]]:
    """Consecutive indices grouped so each group's joined text stays within `max_chars`.

    A text at least `max_chars` long, or one containing the separator itself, travels alone.
    """
    packs: list[tuple[int, ...]] = []
    current: list[int] = []
    size = 0
    for index, text in enumerate(texts):
        alone = len(text) >= max_chars or PACK_SEPARATOR in text
        if current and (alone or size + len(PACK_SEPARATOR) + len(text) > max_chars):
            packs.append(tuple(current))
            current, size = [], 0
        if alone:
            packs.append((index,))
            continue
        size += len(text) + (len(PACK_SEPARATOR) if current else 0)
        current.append(index)
    if current:
        packs.append(tuple(current))
    return packs


def split_shinrai_pack(sources: Sequence[str], content: str, model: str) -> tuple[ShinraiResult, ...] | None:
    """Per-document results from one answer to `PACK_SEPARATOR.join(sources)`; None if it cannot be cut apart.

    The ledger is aligned over the whole pack first; every entry must fall inside one document, the body must split
    into exactly one part per document, and each part must replay from its own ledger slice.
    """
    packed = parse_shinrai(PACK_SEPARATOR.join(sources), content, model)
    bodies = packed.text.split(PACK_SEPARATOR)
    if packed.status not in (LlmStatus.OK, LlmStatus.NO_PII) or len(bodies) != len(sources):
        return None
    starts: list[int] = []
    offset = 0
    for source in sources:
        starts.append(offset)
        offset += len(source) + len(PACK_SEPARATOR)
    parts: list[list[tuple[FooterEntry, int, int]]] = [[] for _ in sources]
    for entry, (start, end) in zip(packed.footer, packed.spans):
        document = bisect_right(starts, start) - 1
        local_start, local_end = start - starts[document], end - starts[document]
        if document < 0 or local_end > len(sources[document]):
            return None
        parts[document].append((entry, local_start, local_end))
    results: list[ShinraiResult] = []
    for source, body, part in zip(sources, bodies, parts):
        expected = tuple((a, b) for _, a, b in part)
        placed = align_replacements(source, body, [(entry.original, entry.replacement) for entry, _, _ in part])
        if placed is None or tuple((a, b) for a, b, _ in placed) != expected:
            return None
        ledger = tuple(_shinrai_ledger_entry(source[a:b], entry) for entry, a, b in part)
        results.append(
            ShinraiResult(
                body,
                LlmStatus.OK if ledger else LlmStatus.NO_PII,
                tuple(entry for entry, _, _ in part),
                ledger,
                model,
                tuple((a, b) for _, a, b in part),
            )
        )
    return tuple(results)
