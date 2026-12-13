"""What a rewrite scrubber left in place of each gold span: kept, removed, regenerated, placeholder or ambiguous.

The story-corpus audit (`blind_mia.radar_slots`) anchors on template literals; here the anchors come from the
original text around each gold span's offsets, clipped at the neighbouring spans so an anchor never contains
another rewritten value. Scrubbers with a replacement ledger (anonymizers, openpipe in replace mode) are read
from the ledger first; the anchor capture is the fallback and a cross-check.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from ..blind_mia.generated_profiles import is_runaway_capture
from ..blind_mia.radar_slots import Slot, normalize_value, trim_candidate
from ..common.text import match_view
from ..faker_radar.replace import REPLACEMENTS_COLUMN as FAKER_REPLACEMENTS_COLUMN
from ..openpii_corpus.profile_values import NUMERIC_TYPES
from ..pii_detect.anonymizer import (
    REPLACEMENTS_COLUMN as ANONYMIZER_REPLACEMENTS_COLUMN,
)
from ..random_split.leak_metrics import GoldSpan, RecordView, ValueMatcher
from .shapes import SAME_TYPE, is_placeholder, looks_like, shape_verdict

KEPT = "kept"
REMOVED = "removed"
REGENERATED = "regenerated"
PLACEHOLDER = "placeholder"
AMBIGUOUS = "ambiguous"
RADAR_OUTCOMES = (KEPT, REMOVED, REGENERATED, PLACEHOLDER, AMBIGUOUS)

# Where the surrogate came from. `ledger_super` pairs cover more than the span (a whole address for a city
# span), so their shape verdict is unreliable and tables can exclude them.
SOURCE_LEDGER = "ledger"
SOURCE_ANCHOR = "anchor"
SOURCE_LEDGER_SUPER = "ledger_super"
SOURCE_NONE = "none"
RADAR_SOURCES = (SOURCE_LEDGER, SOURCE_ANCHOR, SOURCE_LEDGER_SUPER, SOURCE_NONE)

AGREE = "agree"
DISAGREE = "disagree"
LEDGER_ONLY = "ledger_only"
ANCHOR_ONLY = "anchor_only"
NEITHER = "neither"

CAPTURE_OK = "ok"
SHORT_ANCHOR = "short_anchor"
MISSING_ANCHOR = "missing_anchor"
NONUNIQUE_ANCHOR = "nonunique_anchor"
# The anchors closed over a prose chunk (a deletion took the adjacent comma with it, so the right anchor matched
# hundreds of characters downstream); judged with `generated_profiles.is_runaway_capture`.
RUNAWAY_CAPTURE = "runaway_capture"

# Same value as `pii_detect.openpipe_detector.REPLACEMENTS_COLUMN`; importing that module loads torch, which
# the eval's ProcessPool workers must not do. A test pins the two together.
OPENPIPE_REPLACEMENTS_COLUMN = "openpipe_replacements"
# Likewise `pii_detect.radar.REPLACEMENTS_COLUMN` (the module imports torch); its entries carry no `pii_type`.
RADAR_REPLACEMENTS_COLUMN = "radar_replacements"
# Likewise `pii_detect.prompted_llm.REPLACEMENTS_COLUMN`: the prompted LLMs' `_replace` twins and ShinrAI.
LLM_REPLACEMENTS_COLUMN = "llm_replacements"
NO_STATUS = "none"
# Surrogate-vs-value relations over regenerated spans: the surrogate keeps the value's coarse format (runs of
# letters -> A, runs of digits -> D, so `Mary Jones` / `Alex Carter` and `555-123-4567` / `555-987-6543` agree while
# `2024-01-02` / `January 2, 2024` do not) or shares a word of four or more letters with it (the surname kept, the
# mail domain kept). Both mark a template fill rather than a fresh value; the format one is informative for the
# structured kinds only, since nearly every name is `A A`.
SAME_SHAPE = "same_shape"
SHARED_TOKEN = "shared_token"
# The surrogate is another gold span's value of the same document: a capture that landed on an unremoved
# neighbour, or the model swapping two people's values. Cross-document reuse tables read net of it.
SAME_DOC_VALUE = "same_doc_value"
RELATIONS = (SAME_SHAPE, SHARED_TOKEN, SAME_DOC_VALUE)
# Outcomes that put a surrogate in the text, i.e. the ones the variety tables count.
SURROGATE_OUTCOMES = (REGENERATED, PLACEHOLDER)
# A span counts as regenerated when the normalized Levenshtein distance between its value and what stands in its
# place exceeds this; the notebook passes its own threshold, the accumulator only stores the distance histogram.
RADAR_DISTANCE_THRESHOLD = 0.5
DISTANCE_DECIMALS = 2
MIN_SHARED_TOKEN_LETTERS = 4
WORD_RE = re.compile(rf"[^\W\d_]{{{MIN_SHARED_TOKEN_LETTERS},}}", re.UNICODE)
LETTER_RUN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
DIGIT_RUN_RE = re.compile(r"\d+")
SPACE_RUN_RE = re.compile(r"\s+")
ANCHOR_WINDOW_CHARS = 200
ANCHOR_TOKENS = 3
CONTEXT_CHARS = 60
# Same separator as `eval.join_key`, kept local to avoid a circular import.
KEY_SEP = "|"
TOKEN_RE = re.compile(r"\S+")

LedgerEntry = tuple[str, str, str | None]
# `(sample_id, label, value, outcome, surrogate, distance)` of every judged (non-ambiguous, non-kept) span.
SurrogateSink = Callable[[str, str, str, str, str, float], None]


def _key(*parts: object) -> str:
    return KEY_SEP.join(str(part) for part in parts)


def normalize(value: str, label: str) -> str:
    """Digits only for the numeric kinds, else whitespace-collapsed casefold (as the story audit does)."""
    return normalize_value(value, "phone_number" if label in NUMERIC_TYPES else "text")


def surrogate_distance(value: str, surrogate: str, label: str) -> float:
    """Normalized Levenshtein distance between a gold value and its surrogate, both normalised like `normalize`.

    0.0 when the surrogate is the value (case, spacing or separators aside), 1.0 when nothing survives (an empty
    surrogate included); both empty is 0.0.
    """
    return Levenshtein.normalized_distance(normalize(value, label), normalize(surrogate, label))


def distance_bin(distance: float) -> str:
    """Histogram key of a distance: fixed decimals so a threshold can be applied at read time."""
    return f"{distance:.{DISTANCE_DECIMALS}f}"


def edge_anchor(literal: str, side: str, n: int = ANCHOR_TOKENS) -> str:
    """Up to `n` whitespace tokens of `literal` nearest the slot; '' only when it has none.

    Unlike `radar_slots.edge_anchor`, fewer tokens are accepted: benchmark spans often sit one token apart.
    """
    tokens = list(TOKEN_RE.finditer(literal))
    if not tokens:
        return ""
    if side == "left":
        return literal[tokens[max(0, len(tokens) - n)].start() :].strip()
    return literal[: tokens[min(n, len(tokens)) - 1].end()].strip()


def neighbour_bounds(gold: Sequence[GoldSpan], text_len: int) -> list[tuple[int, int]]:
    """`(left_bound, right_bound)` of the anchor literals per span, in the order given.

    A literal stops at the nearest other span, so an anchor never contains a value that is itself rewritten;
    a span overlapped by another (Privasis nests a city inside an address) gets empty literals on the
    overlapped sides, which `capture_span` reports as `short_anchor`.
    """
    order = sorted(range(len(gold)), key=lambda index: (gold[index][1], gold[index][2]))
    bounds = [(0, text_len)] * len(gold)
    previous_max_end = 0
    for position, index in enumerate(order):
        _, start, end, _ = gold[index]
        next_start = gold[order[position + 1]][1] if position + 1 < len(order) else text_len
        left = min(previous_max_end, start)
        right = end if previous_max_end > end or next_start < end else next_start
        bounds[index] = (left, right)
        previous_max_end = max(previous_max_end, end)
    return bounds


def span_slot(text: str, start: int, end: int, prev_end: int, next_start: int) -> Slot:
    """The anchors around `[start, end)`, clipped at the neighbouring spans and to a window of characters."""
    left_literal = text[max(prev_end, start - ANCHOR_WINDOW_CHARS) : start]
    right_literal = text[end : max(end, min(next_start, end + ANCHOR_WINDOW_CHARS))]
    return Slot(
        placeholder="",
        field="",
        left=edge_anchor(left_literal, "left"),
        right=edge_anchor(right_literal, "right"),
        at_start=not text[:start].strip(),
        at_end=not text[end:].strip(),
    )


def capture_span(text: str, slot: Slot) -> tuple[tuple[int, int] | None, str]:
    """`radar_slots.capture_slot` with the captured offsets instead of the text; same statuses."""
    if (not slot.left and not slot.at_start) or (not slot.right and not slot.at_end):
        return None, SHORT_ANCHOR
    if slot.at_start:
        right_at = text.find(slot.right) if slot.right else len(text)
        return ((0, right_at), CAPTURE_OK) if right_at >= 0 else (None, MISSING_ANCHOR)
    if slot.at_end:
        left_at = text.rfind(slot.left)
        return ((left_at + len(slot.left), len(text)), CAPTURE_OK) if left_at >= 0 else (None, MISSING_ANCHOR)
    pairs = []
    search_from = 0
    while (left_at := text.find(slot.left, search_from)) >= 0:
        value_start = left_at + len(slot.left)
        right_at = text.find(slot.right, value_start)
        if right_at >= 0:
            pairs.append((value_start, right_at))
        search_from = left_at + 1
    if len(pairs) != 1:
        return None, MISSING_ANCHOR if not pairs else NONUNIQUE_ANCHOR
    return pairs[0], CAPTURE_OK


def parse_ledger(raw: object) -> list[LedgerEntry]:
    """`(original, replacement, pii_type)` entries of a replacement column; identity pairs are dropped."""
    if raw is None or raw == "":
        return []
    try:
        pairs = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return []
    if not isinstance(pairs, list):
        return []
    entries: list[LedgerEntry] = []
    for pair in pairs:
        if not isinstance(pair, Mapping) or not pair.get("original"):
            continue
        original, replacement = str(pair["original"]), str(pair.get("replacement", ""))
        if original == replacement:
            continue
        pii_type = pair.get("pii_type")
        entries.append((original, replacement, str(pii_type) if pii_type is not None else None))
    return entries


def ledger_of(record: Mapping[str, object]) -> list[LedgerEntry] | None:
    """The record's replacement ledger, None when the scrubber writes none (privasis_cleaner)."""
    for column in (
        ANONYMIZER_REPLACEMENTS_COLUMN,
        OPENPIPE_REPLACEMENTS_COLUMN,
        FAKER_REPLACEMENTS_COLUMN,
        RADAR_REPLACEMENTS_COLUMN,
        LLM_REPLACEMENTS_COLUMN,
    ):
        if column in record:
            return parse_ledger(record[column])
    return None


class RecordLedger:
    """One record's replacement pairs, addressable by the gold value they name."""

    def __init__(self, matcher: ValueMatcher, entries: Sequence[LedgerEntry]) -> None:
        self._matcher = matcher
        self._entries = list(entries)
        self._by_original: dict[str, LedgerEntry] = {}
        # First pair wins, mirroring the scrubbers' longest-first single replacement pass.
        for entry in self._entries:
            self._by_original.setdefault(match_view(entry[0]).casefold(), entry)

    def exact(self, value: str) -> LedgerEntry | None:
        return self._by_original.get(match_view(value).casefold())

    def superstring(self, value: str) -> LedgerEntry | None:
        """A pair whose original contains the value as a whole word (`Dr. Sophia Patel` for `Sophia Patel`)."""
        for entry in self._entries:
            if self._matcher.contains(entry[0], value):
                return entry
        return None


@dataclass(frozen=True)
class SpanVerdict:
    """How one gold span fared, with the surrogate and how it was recovered."""

    outcome: str
    source: str
    surrogate: str
    shape_verdict: str | None
    looks_like: str | None
    anchor_status: str
    claimed_type: str | None
    capture_agreement: str
    anchor_span: tuple[int, int] | None


def _agreement(ledger_entry: LedgerEntry | None, anchor_value: str | None, label: str) -> str:
    if ledger_entry is not None and anchor_value is not None:
        return AGREE if normalize(ledger_entry[1], label) == normalize(anchor_value, label) else DISAGREE
    if ledger_entry is not None:
        return LEDGER_ONLY
    return ANCHOR_ONLY if anchor_value is not None else NEITHER


def classify_span(
    *,
    label: str,
    value: str,
    value_missed: bool,
    scrubbed: str,
    slot: Slot,
    ledger: RecordLedger | None,
) -> SpanVerdict:
    """Outcome of one gold span, in precedence order.

    A value that survives anywhere in the scrubbed text is `kept` (the value track already decided that).
    Otherwise the surrogate is the ledger pair naming the value, else the anchor capture, else a ledger pair
    naming a superstring; none of those is `ambiguous`. A surrogate equal to the value is `kept`, a stand-in
    token `placeholder`, an empty capture `removed`, anything else `regenerated` with its shape verdict.
    """
    anchor_span, anchor_status = capture_span(scrubbed, slot)
    anchor_value = trim_candidate(scrubbed[anchor_span[0] : anchor_span[1]]) if anchor_span is not None else None
    if anchor_value is not None and is_runaway_capture(anchor_value):
        anchor_span, anchor_value, anchor_status = None, None, RUNAWAY_CAPTURE
    ledger_entry = ledger.exact(value) if ledger is not None else None
    agreement = _agreement(ledger_entry, anchor_value, label)
    if value_missed:
        return SpanVerdict(KEPT, SOURCE_NONE, "", None, None, anchor_status, None, agreement, anchor_span)

    claimed_type: str | None = None
    if ledger_entry is not None:
        surrogate, source, claimed_type = ledger_entry[1], SOURCE_LEDGER, ledger_entry[2]
    elif anchor_value is not None:
        surrogate, source = anchor_value, SOURCE_ANCHOR
    else:
        super_entry = ledger.superstring(value) if ledger is not None else None
        if super_entry is None:
            return SpanVerdict(AMBIGUOUS, SOURCE_NONE, "", None, None, anchor_status, None, agreement, None)
        surrogate, source, claimed_type = super_entry[1], SOURCE_LEDGER_SUPER, super_entry[2]

    if normalize(surrogate, label) == normalize(value, label):
        outcome, verdict, kind = KEPT, None, None
    elif is_placeholder(surrogate):
        outcome, verdict, kind = PLACEHOLDER, None, None
    elif not trim_candidate(surrogate):
        outcome, verdict, kind = REMOVED, None, None
    else:
        outcome = REGENERATED
        verdict = shape_verdict(surrogate, label)
        kind = label if verdict == SAME_TYPE else looks_like(surrogate)
    return SpanVerdict(outcome, source, surrogate, verdict, kind, anchor_status, claimed_type, agreement, anchor_span)


def coarse_shape(value: str) -> str:
    """`12 Oak Street` -> `D A A`, `a.b@x.org` -> `A.A@A.A`: runs of letters, digits and spaces collapsed."""
    return SPACE_RUN_RE.sub(" ", DIGIT_RUN_RE.sub("D", LETTER_RUN_RE.sub("A", value)))


def surrogate_relations(value: str, surrogate: str) -> tuple[str, ...]:
    """Which of `RELATIONS` hold between a gold value and the surrogate that replaced it."""
    value, surrogate = trim_candidate(value), trim_candidate(surrogate)
    relations = []
    if coarse_shape(value) == coarse_shape(surrogate):
        relations.append(SAME_SHAPE)
    value_words = {word.casefold() for word in WORD_RE.findall(value)}
    if value_words & {word.casefold() for word in WORD_RE.findall(surrogate)}:
        relations.append(SHARED_TOKEN)
    return tuple(relations)


def _window(text: str, start: int, end: int) -> str:
    return text[max(0, start - CONTEXT_CHARS) : end + CONTEXT_CHARS]


class RadarAccumulator:
    """Per-gold-span regeneration outcomes of one rewrite-scrubber file."""

    def __init__(
        self, matcher: ValueMatcher, *, max_examples: int | None, surrogate_sink: SurrogateSink | None = None
    ) -> None:
        self._matcher = matcher
        self._max_examples = max_examples
        self._surrogate_sink = surrogate_sink
        self.spans = 0
        self.outcomes: Counter[tuple[str, str]] = Counter()
        self.shape_verdicts: Counter[tuple[str, str]] = Counter()
        self.looks_like: Counter[tuple[str, str]] = Counter()
        self.sources: Counter[tuple[str, str]] = Counter()
        self.capture_agreement: Counter[str] = Counter()
        self.ambiguous_reasons: Counter[tuple[str, str]] = Counter()
        self.claimed_types: Counter[tuple[str, str]] = Counter()
        self.status_outcomes: Counter[tuple[str, str]] = Counter()
        # Per (label, distance bin): spans by the normalized Levenshtein distance between value and surrogate.
        # Kept spans sit at 0.00, removed ones at 1.00; ambiguous spans have no surrogate and are not binned.
        self.distances: Counter[tuple[str, str]] = Counter()
        # Every surrogate string per (label, outcome), and the documents each (label, surrogate) occurs in.
        self.surrogates: Counter[tuple[str, str, str]] = Counter()
        self._surrogate_docs: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.relations: Counter[tuple[str, str]] = Counter()
        # The ledger as a whole: every non-identity replacement string, gold-anchored or not.
        self.ledger_pairs = 0
        self.ledger_replacements: Counter[str] = Counter()
        self.examples: dict[str, list[dict]] = defaultdict(list)

    def add(
        self,
        view: RecordView,
        sample_id: str,
        missed_values: Collection[tuple[str, str]],
        status: str | None,
    ) -> None:
        """Classify every gold span of one record; `missed_values` are the value-track `(label, value)` leaks."""
        gold = view.gold_spans
        if not gold:
            return
        entries = ledger_of(view.record)
        ledger = RecordLedger(self._matcher, entries) if entries is not None else None
        if entries:
            self.ledger_pairs += len(entries)
            self.ledger_replacements.update(replacement for _, replacement, _ in entries)
        bounds = neighbour_bounds(gold, len(view.text))
        gold_values = {gold_value for _, _, _, gold_value in gold}
        for (label, start, end, value), (prev_end, next_start) in zip(gold, bounds):
            slot = span_slot(view.text, start, end, prev_end, next_start)
            verdict = classify_span(
                label=label,
                value=value,
                value_missed=(label, value) in missed_values,
                scrubbed=view.scrubbed,
                slot=slot,
                ledger=ledger,
            )
            self._count(sample_id, label, value, verdict, status)
            self._count_surrogate(sample_id, label, value, verdict, gold_values - {value})
            self._example(view, sample_id, label, start, end, value, verdict)

    def _count(self, sample_id: str, label: str, value: str, verdict: SpanVerdict, status: str | None) -> None:
        self.spans += 1
        self.outcomes[(label, verdict.outcome)] += 1
        self.sources[(verdict.outcome, verdict.source)] += 1
        if status is not None:
            self.status_outcomes[(status, verdict.outcome)] += 1
        if verdict.outcome == KEPT:
            self.distances[(label, distance_bin(0.0))] += 1
            return
        if verdict.outcome != AMBIGUOUS:
            distance = surrogate_distance(value, verdict.surrogate, label)
            self.distances[(label, distance_bin(distance))] += 1
            if self._surrogate_sink is not None:
                self._surrogate_sink(sample_id, label, value, verdict.outcome, verdict.surrogate, distance)
        self.capture_agreement[verdict.capture_agreement] += 1
        if verdict.outcome == AMBIGUOUS:
            self.ambiguous_reasons[(label, verdict.anchor_status)] += 1
        if verdict.outcome == REGENERATED and verdict.shape_verdict is not None and verdict.looks_like is not None:
            self.shape_verdicts[(label, verdict.shape_verdict)] += 1
            self.looks_like[(label, verdict.looks_like)] += 1
        if verdict.claimed_type is not None:
            self.claimed_types[(label, verdict.claimed_type)] += 1

    def _count_surrogate(
        self, sample_id: str, label: str, value: str, verdict: SpanVerdict, other_values: Collection[str]
    ) -> None:
        if verdict.outcome not in SURROGATE_OUTCOMES:
            return
        self.surrogates[(label, verdict.outcome, verdict.surrogate)] += 1
        self._surrogate_docs[(label, verdict.surrogate)].add(sample_id)
        if verdict.outcome == REGENERATED:
            for relation in surrogate_relations(value, verdict.surrogate):
                self.relations[(label, relation)] += 1
            if trim_candidate(verdict.surrogate) in other_values:
                self.relations[(label, SAME_DOC_VALUE)] += 1

    def _example(
        self, view: RecordView, sample_id: str, label: str, start: int, end: int, value: str, verdict: SpanVerdict
    ) -> None:
        if verdict.outcome == KEPT:
            return
        key = (
            _key(label, verdict.outcome, verdict.shape_verdict)
            if verdict.outcome == REGENERATED
            else _key(label, verdict.outcome)
        )
        bucket = self.examples[key]
        if self._max_examples is not None and len(bucket) >= self._max_examples:
            return
        if verdict.anchor_span is not None:
            context = _window(view.scrubbed, *verdict.anchor_span)
        elif verdict.surrogate and (at := view.scrubbed.find(verdict.surrogate)) >= 0:
            context = _window(view.scrubbed, at, at + len(verdict.surrogate))
        else:
            context = _window(view.text, start, end)
        bucket.append(
            {
                "sample_id": sample_id,
                "label": label,
                "value": value,
                "surrogate": verdict.surrogate,
                "source": verdict.source,
                "outcome": verdict.outcome,
                "shape_verdict": verdict.shape_verdict,
                "looks_like": verdict.looks_like,
                "claimed_type": verdict.claimed_type,
                "context": context,
            }
        )

    def result(self) -> dict:
        """The serializable counters, keyed with the same `|`-joined convention as the span eval."""
        return {
            "spans": self.spans,
            "outcomes": {_key(*key): count for key, count in self.outcomes.items()},
            "shape_verdicts": {_key(*key): count for key, count in self.shape_verdicts.items()},
            "looks_like": {_key(*key): count for key, count in self.looks_like.items()},
            "sources": {_key(*key): count for key, count in self.sources.items()},
            "capture_agreement": dict(self.capture_agreement),
            "ambiguous_reasons": {_key(*key): count for key, count in self.ambiguous_reasons.items()},
            "claimed_types": {_key(*key): count for key, count in self.claimed_types.items()},
            "status_outcomes": {_key(*key): count for key, count in self.status_outcomes.items()},
            "distances": {_key(*key): count for key, count in self.distances.items()},
            "surrogates": {_key(*key): count for key, count in self.surrogates.items()},
            "surrogate_docs": {_key(*key): len(docs) for key, docs in self._surrogate_docs.items()},
            "relations": {_key(*key): count for key, count in self.relations.items()},
            "ledger_pairs": self.ledger_pairs,
            "ledger_replacements": dict(self.ledger_replacements),
            "examples": dict(self.examples),
        }
