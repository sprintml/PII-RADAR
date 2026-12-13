from __future__ import annotations

import bisect
import difflib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import pandas as pd

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, SCRUBBED_DIR, split_scrubbed_stem
from ..common.scrubber_names import base_scrubber, is_rewrite_scrubber, presidio_threshold
from ..common.text import match_view
from ..openpii_corpus.training_metadata import overlapping_pii_type
from ..pii_detect.anonymizer import REPLACEMENTS_COLUMN, STATUS_COLUMN, UNMATCHED_COLUMN
from ..random_split.leak_metrics import (
    IGNORED_GT_TYPE,
    NO_GT_TYPE,
    GoldSpan,
    RecordView,
    ScrubbedFileAccumulator,
    ValueMatcher,
    gold_spans_of,
    mask_coverage,
    mask_covered_chars,
)
from .export import SPAN_EXTRA_KEYS
from .gold_anchor import AnchorChanges, anchor_record
from .labels import is_equivalent
from .radar import RADAR_DISTANCE_THRESHOLD, RadarAccumulator, SurrogateSink, ledger_of
from .registry import (
    EVAL_BENCHMARK_NAMES,
    NEMOTRON_TEST,
    PII_MASKING_300K_VALIDATION,
    PRIVASIS_ZERO_HARD,
    PRIVASIS_ZERO_VANILLA,
    REDACT_FULL,
    SPEC_BY_NAME,
    SPY_LEGAL,
    SPY_MEDICAL,
    classify_benchmark_dir,
)
from .units import (
    DIGIT_KINDS,
    FULL,
    MIN_DIGIT_BODY,
    MISSED,
    PARTIAL,
    ScrubbedIndex,
    covered_verdict,
    digit_body,
    identifying_units,
    mask_flags,
    unit_survives,
    units_verdict,
)

# Bump when the accumulator logic changes; cached results with another version are recomputed.
# 2-7: the `radar` sub-result (what the rewriters left in place of each gold span) with its surrogate counters and
#      `distances`; `ledger_confusion` / `ledger_skipped` and `word_confusion` / `diff_skipped`, the replacement-pair
#      and word-diff precision of the rewriters.
# 8-13: the gold is cleaned before scoring: Privasis ``Label: `` prefixes cut (`gold_prefix`), every span re-anchored
#      onto its value (`gold_anchor`), partial disclosures and spans that annotate no personal data retired into
#      `ignore_spans` (`gold_anchor`, `gold_sensitivity`), labels re-derived from `source_label` (`gold_label`); 10
#      added `untouched_spans`.
# 14-16: the token level (`token_outcomes` / `token_confusion` / `tokens`), the strict / relaxed switch (`MODES`) with
#      the spill counters, and the character level (`mask_chars` / `word_chars`, `char_gold` / `char_full` /
#      `char_removed`).
# 17: the span level scores disclosure on identifying units (`units.py`), one rule for a mask and a surrogate; the
#     token and character levels score the edit alone, over the characters of word tokens.
# 18: the address units narrow to the street name and numbers are no unit: the first cut read `County`, `Basement`,
#     `Portugal` or a stray `208` as leaks and cost the rewriters 20-60 points of ADDRESS recall.
EVAL_VERSION = 18
MAX_EXAMPLES = 20
CONTEXT_CHARS = 60
KEY_SEP = "|"
SCRUBBED_GLOB = "documents.*.jsonl"
CACHE_SUFFIX = ".json"
PARTIAL_SUFFIX = ".partial"
CACHE_RESULT_KEY = "result"
# The header (version, universe, source stamp) precedes `result` in the cache file; 64 KB covers any path.
CACHE_HEADER_BYTES = 1 << 16
LINE_COUNT_CHUNK = 1 << 24
# Completeness is checked on every scrubbed file before each eval, which otherwise rereads
# every byte on disk just to count newlines. The stamp is the file's own size and mtime.
LINE_COUNT_CACHE = BENCHMARK_EVAL_DIR / "line_counts.json"

OUTCOMES = (FULL, PARTIAL, MISSED)
# The relaxed reading of a gold span: `touched` when at least one identifying unit of it was removed, `untouched`
# when none was -- since EVAL_VERSION 17 exactly the `missed` spans. A re-cased name or a regrouped phone number is
# untouched: nothing identifying went away. The counter keeps its old name so the notebooks read the same way.
TOUCHED = "touched"
UNTOUCHED = "untouched"
UNTOUCHED_KEY = "untouched_spans"
# The two readings every level is scored in. `strict` follows the OpenAI Privacy Filter eval and PII-TRACE's span
# containment: a gold span is a hit only when every identifying unit of it is removed (`full`), a detection only when
# it lies inside the gold (see `MASK_SPILL_KEY`), a token only when fully covered. `relaxed` is PII-TRACE's span
# overlap: a gold span with at least one unit removed, any overlap of a detection with gold, any coverage of a token.
# Strict <= relaxed on every level by construction.
STRICT = "strict"
RELAXED = "relaxed"
MODES = (STRICT, RELAXED)
# Column names of the readings; `recall_lenient` (full + partial spans) is reported but not switchable.
RECALL_STRICT = "recall_strict"
RECALL_LENIENT = "recall_lenient"
RECALL_RELAXED = "recall_relaxed"
PRECISION_STRICT = "precision_strict"
PRECISION_RELAXED = "precision_relaxed"
F1_STRICT = "f1_strict"
F1_RELAXED = "f1_relaxed"

ALIGNED_TRACK = "aligned"
VALUE_TRACK = "value"
PRIMARY_TRACK = "primary"

# Replacement-list outcomes of the anonymizers, per gold value.
HANDLED_FULL = "handled_full"
HANDLED_PARTIAL = "handled_partial"
IDENTITY_ONLY = "identity_only"
UNHANDLED = "unhandled"
MIN_PARTIAL_ORIGINAL_LEN = 3

# Replacement-pair precision of the rewrite scrubbers: each applied ledger pair is judged like a mask token.
# Pairs without a claimed type (the anonymizers) carry this label; openpipe_radar pairs carry their `pii_type`.
REPLACEMENT_LABEL = "REPLACEMENT"
# Pairs excluded from precision: the original never occurs in the source text, or still survives in the output.
UNLOCATED = "unlocated"
UNAPPLIED = "unapplied"
PRECISION_FROM_MASKS = "masks"
PRECISION_FROM_REPLACEMENTS = "replacements"
PRECISION_FROM_DIFF = "diff"

WORD_LABEL = "WORD"
WORD_RE = re.compile(r"\w+")
INSERTED_AT_GOLD = "inserted_at_gold"
UNTYPED_GOLD = frozenset({NO_GT_TYPE, IGNORED_GT_TYPE})

# Strict span precision. A detection over gold *spills* when it also touches a clean word token: a `WORD_RE` token of
# the source text under no gold span and no ignore span. Whitespace and punctuation are no tokens, so one mask over
# adjacent gold fragments (street, city, zip) is contained, while a mask over `Age 34` for the gold `34` spills on
# `Age`. A spilling detection is a relaxed hit and a strict false positive. The counters hold the spilling subset of
# the hits of `mask_confusion` / `ledger_confusion`, keyed the same way. A ledger occurrence spills only through a
# clean token the word diff actually changed (the pair's original is the model's claim, the diff is what happened:
# `Dear Mary Jones -> Dear Ann Smith` leaves `Dear` alone); the diff route has no spill and reads the same in both
# modes.
MASK_SPILL_KEY = "mask_spill"
LEDGER_SPILL_KEY = "ledger_spill"
SPILL_KEY_BY_SOURCE: Mapping[str, str] = MappingProxyType(
    {PRECISION_FROM_MASKS: MASK_SPILL_KEY, PRECISION_FROM_REPLACEMENTS: LEDGER_SPILL_KEY}
)
# Examples bucket of the spilling detections (`track|label|spill`), next to the outcome buckets.
SPILL = "spill"

# Character level (PII-TRACE's primary metric), read over the characters of `WORD_RE` tokens: whitespace and
# punctuation carry no personal information, so a mask over `Mary Jones` and a surrogate `Alex Carter` both remove
# the nine characters of the two words. The precision side is mode-free: `mask_chars` / `word_chars` count the token
# characters under the masks / in the words a rewriter changed by the gold label beneath each character (`NONE` = a
# false-positive character, `IGNORED` excluded), keyed `detection_label|gold_label`; the ledger is a claim, not
# characters, and has no counter. The recall side is `{label: chars}` on the primary track: `char_gold` the token
# characters of the gold spans, `char_removed` the covered ones (relaxed), `char_full` those of the token pieces
# covered whole (strict). The span verdict plays no part: the character level reads the edit, the span level the
# disclosure.
MASK_CHARS_KEY = "mask_chars"
WORD_CHARS_KEY = "word_chars"
CHAR_GOLD_KEY = "char_gold"
CHAR_FULL_KEY = "char_full"
CHAR_REMOVED_KEY = "char_removed"
CHAR_STRICT = "char_strict"
CHAR_RELAXED = "char_relaxed"

# Token level, next to the span level. Every `WORD_RE` token of the source text is one unit: *PII* when it overlaps a
# gold span, *ignored* when it overlaps an ignore span and no gold span, *clean* otherwise. Its *coverage* is the
# fraction of its characters under the scrubber's detections: the aligned masks, or on the value track the source
# words the case-insensitive word diff put in a `replace` / `delete` opcode (inserted words are no source token). A
# surrogate that keeps the `com` of an e-mail leaves that token uncovered: the token level says how much of the text
# was altered, the span level whether the person is still identifiable, and the two disagree on purpose.
# `token_confusion` (`detection_label|gold_label`) counts every token with coverage, the ones over `NONE` being the
# false positives; `token_outcomes` (`label|outcome|state`) counts the PII tokens of every gold span by their own
# coverage (`masked` = all, `partial` = some, `unmasked` = none) and the span's verdict. Strict token recall counts
# the `masked` tokens, relaxed the tokens with any coverage.
TOKEN_CONFUSION_KEY = "token_confusion"
TOKEN_OUTCOMES_KEY = "token_outcomes"
TOKENS_KEY = "tokens"
TOKEN_MASKED = "masked"
TOKEN_PARTIAL = "partial"
TOKEN_UNMASKED = "unmasked"
TOKEN_STRICT = "token_strict"
TOKEN_RELAXED = "token_relaxed"

GROUP_FIELDS_BY_BENCHMARK: Mapping[str, tuple[tuple[str, ...], ...]] = MappingProxyType(
    {
        NEMOTRON_TEST: (("meta", "locale"), ("meta", "document_format")),
        PII_MASKING_300K_VALIDATION: (("language",),),
        PRIVASIS_ZERO_HARD: (("meta", "region"),),
        PRIVASIS_ZERO_VANILLA: (("meta", "region"),),
        SPY_LEGAL: (("meta", "split"),),
        SPY_MEDICAL: (("meta", "split"),),
        REDACT_FULL: (
            ("language",),
            ("script",),
            ("meta", "format"),
            ("meta", "domain"),
            ("meta", "code_switching"),
            ("meta", "difficulty"),
            ("meta", "official_split"),
        ),
    }
)

FRAME_KEY_COLS = ("benchmark", "dataset", "data_type", "scrubber")
KEY_COLUMNS = (*FRAME_KEY_COLS, "base_scrubber", "threshold", "rewrite")


CHANGED_OR_NOT_THRESHOLD = 0.0

LabelThreshold = Callable[[str], float]
ThresholdResolver = Callable[[str, str], float]


def join_key(*parts: object) -> str:
    return KEY_SEP.join(str(part) for part in parts)


def split_key(key: str) -> tuple[str, ...]:
    return tuple(key.split(KEY_SEP))


def _joined(counter: Mapping[tuple, object]) -> dict[str, object]:
    return {join_key(*key): value for key, value in counter.items()}


def record_groups(record: Mapping[str, object], benchmark: str) -> list[tuple[str, str]]:
    """`(field, value)` breakdown axes of one record; missing or null fields are skipped."""
    groups: list[tuple[str, str]] = []
    for path in GROUP_FIELDS_BY_BENCHMARK.get(benchmark, ()):
        value: object = record
        for key in path:
            value = value.get(key) if isinstance(value, Mapping) else None
        if value is not None and value != "":
            groups.append((path[-1], str(value)))
    return groups


def span_groups(span: Mapping[str, object]) -> list[tuple[str, str]]:
    """The breakdown axes a gold span carries itself: the source facts the export kept on it."""
    return [(field, str(span[field])) for field in SPAN_EXTRA_KEYS if span.get(field) is not None]


class ValueVerdict(NamedTuple):
    """A gold value's verdict on the value track: the outcome, the units that survived, and whether the whole value did."""

    outcome: str
    survivors: tuple[str, ...]
    leaked: bool


def value_verdict(
    matcher: ValueMatcher, scrubbed: str, view: str, index: ScrubbedIndex, label: str, value: str
) -> ValueVerdict:
    """The value-track verdict of one gold value (see `units.identifying_units`).

    `missed` when the value or every identifying unit of it survives in the scrubbed text, `full` when no unit does,
    `partial` in between; a kind without units is `full` exactly when the value is gone. The whole value is searched
    boundary-guarded in `view` (`match_view(scrubbed)`); a numeric kind (`units.DIGIT_KINDS`) also survives through its
    digit body whatever the grouping (`index` is the `ScrubbedIndex` of the view), so `326_874_5772` still leaks
    `326-874-5772`.
    """
    leaked = matcher.pattern(value).search(view) is not None
    if not leaked and label in DIGIT_KINDS:
        body = digit_body(value)
        leaked = len(body) >= MIN_DIGIT_BODY and index.contains_body(body)
    units = identifying_units(label, value)
    verdict = units_verdict(leaked, units, [unit_survives(matcher, scrubbed, index, unit) for unit in units])
    return ValueVerdict(verdict.outcome, verdict.survivors, leaked)


def parse_replacements(raw: object) -> list[tuple[str, str]]:
    """`(original, replacement)` pairs of an anonymizer record; the column is a JSON string, sometimes a list."""
    if raw is None or raw == "":
        return []
    pairs = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(pairs, list):
        return []
    return [
        (str(pair.get("original", "")), str(pair.get("replacement", "")))
        for pair in pairs
        if isinstance(pair, Mapping) and pair.get("original")
    ]


def _targets(matcher: ValueMatcher, value: str, folded_value: str, original: str) -> bool:
    """Whether a replacement pair's `original` names the gold value or a superstring of it."""
    return match_view(original).casefold() == folded_value or matcher.contains(original, value)


def _targets_part(matcher: ValueMatcher, value: str, original: str) -> bool:
    return len(original) >= MIN_PARTIAL_ORIGINAL_LEN and matcher.contains(value, original)


def replacement_outcome(
    matcher: ValueMatcher,
    value: str,
    originals: Sequence[str],
    identity_originals: Sequence[str],
) -> str:
    """How the anonymizer's replacement list treated one gold value.

    `handled_full` when a non-identity pair names the value (or a superstring: `Dr. Sophia Patel` for the
    gold `Sophia Patel`), `handled_partial` when a pair rewrote only part of it (a surname), `identity_only`
    when the only pairs naming it map it onto itself, else `unhandled`.
    """
    folded = match_view(value).casefold()
    if any(_targets(matcher, value, folded, original) for original in originals):
        return HANDLED_FULL
    if any(_targets_part(matcher, value, original) for original in originals):
        return HANDLED_PARTIAL
    if any(
        _targets(matcher, value, folded, original) or _targets_part(matcher, value, original)
        for original in identity_originals
    ):
        return IDENTITY_ONLY
    return UNHANDLED


def context_window(text: str, start: int, end: int) -> str:
    return text[max(0, start - CONTEXT_CHARS) : end + CONTEXT_CHARS]


TypedSpan = tuple[str, int, int]
# `(sample_id, label, value, outcome)` of every gold span on the primary track, for callers that need the
# values behind the counts (the blind-MIA populations).
SpanSink = Callable[[str, str, str, str], None]
TokenSpan = tuple[int, int]


def gold_label_under(
    typed_gold: Sequence[TypedSpan],
    ignored: Sequence[TypedSpan],
    start: int,
    end: int,
) -> str:
    """The gold label a detection over `[start, end)` hits, `IGNORED` for an ignore span, else `NONE`."""
    best = overlapping_pii_type(typed_gold, start, end)
    if best is not None:
        return best
    if ignored and overlapping_pii_type(ignored, start, end) is not None:
        return IGNORED_GT_TYPE
    return NO_GT_TYPE


def touches_span(typed_spans: Sequence[TypedSpan], position: int) -> bool:
    """Whether an insertion point lies inside or at the edge of any span."""
    return any(start <= position <= end for _, start, end in typed_spans)


def tokens_overlapping(
    tokens: Sequence[TokenSpan], starts: Sequence[int], start: int, end: int
) -> list[TokenSpan]:
    """The tokens of `tokens` (sorted, non-overlapping; `starts` = their start offsets) overlapping `[start, end)`."""
    hi = bisect.bisect_left(starts, end)
    lo = hi
    while lo > 0 and tokens[lo - 1][1] > start:
        lo -= 1
    return list(tokens[lo:hi])


def merge_intervals(intervals: Iterable[TokenSpan]) -> list[TokenSpan]:
    """The union of `[start, end)` intervals as sorted, disjoint intervals; overlapping or touching ones are joined."""
    merged: list[TokenSpan] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class RecordGeometry(NamedTuple):
    """The span and token layout of one record, computed once and shared by every step of `SpanAccumulator.add`.

    `clean` holds the word tokens under no gold span and no ignore span (see `MASK_SPILL_KEY`); `starts` and
    `clean_starts` are the start offsets `tokens_overlapping` bisects on.
    """

    typed_gold: list[TypedSpan]
    ignored: list[TypedSpan]
    tokens: list[TokenSpan]
    starts: list[int]
    clean: list[TokenSpan]
    clean_starts: list[int]


def record_geometry(view: RecordView, gold: Sequence[GoldSpan]) -> RecordGeometry:
    typed_gold = [(label, start, end) for label, start, end, _ in gold]
    ignore_spans = gold_spans_of({"spans": view.record.get("ignore_spans") or []})
    ignored = [(label, start, end) for label, start, end, _ in ignore_spans]
    tokens = [match.span() for match in WORD_RE.finditer(view.text)]
    starts = [start for start, _ in tokens]
    covered: set[TokenSpan] = set()
    for _, start, end in (*typed_gold, *ignored):
        covered.update(tokens_overlapping(tokens, starts, start, end))
    clean = [token for token in tokens if token not in covered]
    return RecordGeometry(typed_gold, ignored, tokens, starts, clean, [start for start, _ in clean])


def clean_tokens_under(geometry: RecordGeometry, start: int, end: int) -> list[TokenSpan]:
    """The clean word tokens a detection over `[start, end)` touches: it spills when there is one (`MASK_SPILL_KEY`)."""
    return tokens_overlapping(geometry.clean, geometry.clean_starts, start, end)


def char_labels_under(
    typed_gold: Sequence[TypedSpan],
    ignored: Sequence[TypedSpan],
    start: int,
    end: int,
) -> Counter[str]:
    """The characters of `[start, end)` by the gold label beneath each (see `MASK_CHARS_KEY`).

    A character under a gold span takes that span's label (the earliest span wins where gold spans nest), one under
    an ignore span alone is `IGNORED`, any other `NONE`.
    """
    labels = [NO_GT_TYPE] * (end - start)
    # Each layer overwrites the ones before it: the ignore spans, then the gold spans from last to first, so the
    # earliest gold span has the last word where two of them nest.
    layers = [(IGNORED_GT_TYPE, span_start, span_end) for _, span_start, span_end in ignored]
    for label, span_start, span_end in [*layers, *reversed(typed_gold)]:
        lo, hi = max(span_start, start) - start, min(span_end, end) - start
        if hi > lo:
            labels[lo:hi] = [label] * (hi - lo)
    return Counter(labels)


def token_parts(geometry: RecordGeometry, start: int, end: int) -> list[TokenSpan]:
    """The pieces of `[start, end)` that lie on word tokens: every overlapping token clipped to the interval."""
    return [
        (max(token_start, start), min(token_end, end))
        for token_start, token_end in tokens_overlapping(geometry.tokens, geometry.starts, start, end)
    ]


class CharCoverage(NamedTuple):
    """The token characters of a gold span: all of them, the covered ones, and those of the pieces covered whole."""

    gold: int
    covered: int
    full: int


def char_coverage(geometry: RecordGeometry, detections: Sequence[TypedSpan], start: int, end: int) -> CharCoverage:
    """`CharCoverage` of `[start, end)` under `detections`: the aligned masks, or the words a rewriter changed."""
    gold = covered = full = 0
    for lo, hi in token_parts(geometry, start, end):
        part = mask_covered_chars(detections, lo, hi)
        gold += hi - lo
        covered += part
        if part == hi - lo:
            full += part
    return CharCoverage(gold, covered, full)


def token_state(coverage: float) -> str:
    """`masked` for a fully covered token, `partial` for a touched one, `unmasked` otherwise."""
    if coverage >= 1.0:
        return TOKEN_MASKED
    return TOKEN_PARTIAL if coverage > 0.0 else TOKEN_UNMASKED


def _f1(precision: float, recall: float) -> float:
    if math.isnan(precision) or math.isnan(recall):
        return math.nan
    return _ratio(2 * precision * recall, precision + recall)


class SpanAccumulator:
    """Per-gold-span outcomes, mask verdicts, breakdown axes and anonymizer diagnostics of one file."""

    def __init__(
        self,
        benchmark: str,
        *,
        scrubber: str | None = None,
        max_examples: int | None = MAX_EXAMPLES,
        span_sink: SpanSink | None = None,
        surrogate_sink: SurrogateSink | None = None,
    ) -> None:
        self._benchmark = benchmark
        self._max_examples = max_examples
        self._span_sink = span_sink
        self._matcher = ValueMatcher()
        # Gated on the scrubber name: an anonymizer record returned unchanged is on the aligned track.
        self._diff = scrubber is not None and is_rewrite_scrubber(scrubber)
        self._radar = (
            RadarAccumulator(self._matcher, max_examples=max_examples, surrogate_sink=surrogate_sink)
            if self._diff
            else None
        )
        self.records = 0
        self.records_with_gold = 0
        self.gold_spans = 0
        self.n_masks = 0
        self.track_records: Counter[str] = Counter()
        self.span_outcomes: Counter[tuple[str, str, str]] = Counter()
        # `(track, label)` counts of the `missed` gold spans (`UNTOUCHED`).
        self.untouched_spans: Counter[tuple[str, str]] = Counter()
        self.char_gold: Counter[str] = Counter()
        self.char_full: Counter[str] = Counter()
        self.char_removed: Counter[str] = Counter()
        self.exact_boundary: Counter[str] = Counter()
        self.gold_confusion: Counter[tuple[str, str]] = Counter()
        self.mask_confusion: Counter[tuple[str, str]] = Counter()
        self.mask_spill: Counter[tuple[str, str]] = Counter()
        self.ledger_spill: Counter[tuple[str, str]] = Counter()
        self.mask_chars: Counter[tuple[str, str]] = Counter()
        self.word_chars: Counter[tuple[str, str]] = Counter()
        self.group_outcomes: Counter[tuple[str, str, str, str]] = Counter()
        self.anonymizer_records = 0
        self.status_counts: Counter[str] = Counter()
        self.pairs_total = 0
        self.identity_pairs = 0
        self.unmatched_total = 0
        self.replacement_outcomes: Counter[tuple[str, str]] = Counter()
        self.ledger_confusion: Counter[tuple[str, str]] = Counter()
        self.ledger_skipped: Counter[str] = Counter()
        self.word_confusion: Counter[tuple[str, str]] = Counter()
        self.diff_skipped: Counter[str] = Counter()
        self.token_confusion: Counter[tuple[str, str]] = Counter()
        self.token_outcomes: Counter[tuple[str, str, str]] = Counter()
        self.tokens = 0
        self.examples: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        # `(label, change)` counts of `gold_anchor.anchor_record`, fed by the caller that anchored the record.
        self.gold_anchor: AnchorChanges = Counter()

    def _example(
        self,
        track: str,
        label: str,
        outcome: str,
        *,
        sample_id: str,
        value: str,
        mask_label: str | None,
        context: str,
        units: Sequence[str] | None = None,
    ) -> None:
        bucket = self.examples[(track, label, outcome)]
        if self._max_examples is not None and len(bucket) >= self._max_examples:
            return
        example: dict[str, object] = {
            "sample_id": sample_id,
            "label": label,
            "value": value,
            "outcome": outcome,
            "mask_label": mask_label,
        }
        if units is not None:
            example["units"] = list(units)
        example["context"] = context
        bucket.append(example)

    def _count_outcome(self, track: str, label: str, outcome: str) -> None:
        self.span_outcomes[(track, label, outcome)] += 1
        if outcome == MISSED:
            self.untouched_spans[(track, label)] += 1

    def add(self, view: RecordView) -> None:
        record = view.record
        gold = view.gold_spans
        raw_spans = list(record.get("spans") or ())
        sample_id = str(record.get("sample_id") or record.get("user_id") or self.records)
        self.records += 1
        self.gold_spans += len(gold)
        if gold:
            self.records_with_gold += 1
        groups = record_groups(record, self._benchmark)
        axes = [[*groups, *span_groups(raw_spans[i])] if i < len(raw_spans) else groups for i in range(len(gold))]
        aligned = view.aligned_masks is not None
        self.track_records[ALIGNED_TRACK if aligned else VALUE_TRACK] += 1
        geometry = record_geometry(view, gold)

        # Value track first: it is the primary track when the masks do not align.
        index = ScrubbedIndex(view.view)
        verdicts: dict[tuple[str, str], ValueVerdict] = {}
        for label, _, _, value in gold:
            key = (label, value)
            if key not in verdicts:
                verdicts[key] = value_verdict(self._matcher, view.scrubbed, view.view, index, label, value)
            self._count_outcome(VALUE_TRACK, label, verdicts[key].outcome)

        # The word diff runs before the value-track pass, which reads the changed words as the record's detections,
        # and before the ledger step: a ledger occurrence spills only through words the rewrite changed. A masker
        # record whose masks failed to align is diffed too, for its token and character coverage only: its changed
        # words are no detections to judge (`word_confusion` would otherwise hijack the file's precision route).
        changed: set[TokenSpan] = set()
        if aligned:
            self._add_aligned(view, gold, axes, sample_id, geometry)
        else:
            changed = self._add_diff(view, geometry)
            self._add_value_track(view, gold, axes, sample_id, geometry, verdicts, changed)

        status = record.get(STATUS_COLUMN)
        if status is not None:
            self._add_anonymizer(record, str(status), gold)
        ledger = ledger_of(record)
        if ledger is not None:
            self._add_ledger(view, ledger, geometry, changed)
        if self._radar is not None:
            # The regenerated-values analysis asks whether the value itself survived, not whether its units did.
            missed = {key for key, verdict in verdicts.items() if verdict.leaked}
            self._radar.add(view, sample_id, missed, None if status is None else str(status))

    def _count_primary(
        self,
        sample_id: str,
        label: str,
        value: str,
        outcome: str,
        axes: Sequence[tuple[str, str]],
        chars: CharCoverage,
    ) -> None:
        """Count one gold span on the primary track: its outcome, its token characters and its breakdown axes."""
        self._count_outcome(PRIMARY_TRACK, label, outcome)
        self.char_gold[label] += chars.gold
        self.char_full[label] += chars.full
        self.char_removed[label] += chars.covered
        if self._span_sink is not None:
            self._span_sink(sample_id, label, value, outcome)
        for field, group_value in axes:
            self.group_outcomes[(field, group_value, label, outcome)] += 1

    def _add_aligned(
        self,
        view: RecordView,
        gold: Sequence[GoldSpan],
        axes: Sequence[Sequence[tuple[str, str]]],
        sample_id: str,
        geometry: RecordGeometry,
    ) -> None:
        """The primary-track, token and character reading of a record whose masks align onto its text.

        Each gold span is judged on its identifying units under the masks (`units.covered_verdict`), the rule the value
        track applies to a rewrite, so `[EMAIL]@gmail.com` and `willard@gmail.com` read alike.
        """
        masks = view.aligned_masks or []
        self.n_masks += len(masks)
        exact = {(start, end) for _, start, end in masks}
        outcomes: list[str] = []
        for (label, start, end, value), span_axes in zip(gold, axes):
            verdict = covered_verdict(
                identifying_units(label, value), view.text, start, end, mask_flags(masks, start, end)
            )
            outcome = verdict.outcome
            outcomes.append(outcome)
            self._count_outcome(ALIGNED_TRACK, label, outcome)
            self._count_primary(sample_id, label, value, outcome, span_axes, char_coverage(geometry, masks, start, end))
            if (start, end) in exact:
                self.exact_boundary[label] += 1
            dominant = overlapping_pii_type(masks, start, end) if outcome != MISSED else None
            if dominant is not None:
                self.gold_confusion[(label, dominant)] += 1
            if outcome != FULL:
                self._example(
                    ALIGNED_TRACK,
                    label,
                    outcome,
                    sample_id=sample_id,
                    value=value,
                    mask_label=dominant,
                    context=context_window(view.text, start, end),
                    units=verdict.survivors,
                )
        for mask_label, start, end in masks:
            gold_label = gold_label_under(geometry.typed_gold, geometry.ignored, start, end)
            self.mask_confusion[(mask_label, gold_label)] += 1
            if gold_label not in UNTYPED_GOLD and clean_tokens_under(geometry, start, end):
                self.mask_spill[(mask_label, gold_label)] += 1
                self._example(
                    ALIGNED_TRACK,
                    gold_label,
                    SPILL,
                    sample_id=sample_id,
                    value=view.text[start:end],
                    mask_label=mask_label,
                    context=context_window(view.text, start, end),
                )
            self._add_detection_chars(self.mask_chars, geometry, mask_label, start, end)
        self._add_tokens(
            geometry,
            gold,
            lambda start, end: (overlapping_pii_type(masks, start, end), mask_coverage(masks, start, end)),
            verdicts=outcomes,
        )

    def _add_detection_chars(
        self,
        counter: Counter[tuple[str, str]],
        geometry: RecordGeometry,
        detection_label: str,
        start: int,
        end: int,
    ) -> None:
        """Count the token characters of a detection over `[start, end)` by the gold label beneath each (`MASK_CHARS_KEY`)."""
        for lo, hi in token_parts(geometry, start, end):
            for char_label, count in char_labels_under(geometry.typed_gold, geometry.ignored, lo, hi).items():
                counter[(detection_label, char_label)] += count

    def _add_tokens(
        self,
        geometry: RecordGeometry,
        gold: Sequence[GoldSpan],
        covered_by: Callable[[int, int], tuple[str | None, float]],
        *,
        verdicts: Sequence[str],
        detections: bool = True,
    ) -> None:
        """The token-level reading of one record (see `TOKEN_CONFUSION_KEY`).

        `covered_by(start, end)` names the detection over the token at `[start, end)` and the fraction of the token
        it covers. Every token with coverage enters `token_confusion` (unless `detections` is off: a record whose
        detections cannot be judged); every PII token enters `token_outcomes` under its span's verdict (`verdicts`, one
        per gold span), once per gold span it lies under.
        """
        tokens = geometry.tokens
        self.tokens += len(tokens)
        covered = {span: covered_by(*span) for span in tokens}
        if detections:
            for (start, end), (detection_label, coverage) in covered.items():
                if coverage > 0.0:
                    gold_label = gold_label_under(geometry.typed_gold, geometry.ignored, start, end)
                    self.token_confusion[(str(detection_label), gold_label)] += 1
        for (label, start, end, _), outcome in zip(gold, verdicts):
            for span in tokens_overlapping(tokens, geometry.starts, start, end):
                self.token_outcomes[(label, outcome, token_state(covered[span][1]))] += 1

    def _add_value_track(
        self,
        view: RecordView,
        gold: Sequence[GoldSpan],
        axes: Sequence[Sequence[tuple[str, str]]],
        sample_id: str,
        geometry: RecordGeometry,
        verdicts: Mapping[tuple[str, str], ValueVerdict],
        changed: set[TokenSpan],
    ) -> None:
        """The primary-track, token and character reading of a record whose output does not align onto its text.

        The span verdicts are the value verdicts. On the token and character levels the detections are the source
        words the diff `changed`, read like masks; nothing is inferred from the span verdict. A masker record that fell
        here because its masks failed to align has no detections to judge, so it enters the recall side only.
        """
        detections = [(WORD_LABEL, start, end) for start, end in merge_intervals(changed)]
        for (label, start, end, value), span_axes in zip(gold, axes):
            verdict = verdicts[(label, value)]
            chars = char_coverage(geometry, detections, start, end)
            self._count_primary(sample_id, label, value, verdict.outcome, span_axes, chars)
            if verdict.outcome != FULL:
                match = self._matcher.pattern(value).search(view.view)
                found = match.span() if match is not None else (0, 0)
                self._example(
                    VALUE_TRACK,
                    label,
                    verdict.outcome,
                    sample_id=sample_id,
                    value=value,
                    mask_label=None,
                    context=context_window(view.scrubbed, *found),
                    units=verdict.survivors,
                )
        if self._diff:
            for _, start, end in detections:
                self._add_detection_chars(self.word_chars, geometry, WORD_LABEL, start, end)
        self._add_tokens(
            geometry,
            gold,
            lambda start, end: (WORD_LABEL, mask_coverage(detections, start, end)),
            verdicts=[verdicts[(label, value)].outcome for label, _, _, value in gold],
            detections=self._diff,
        )

    def _add_ledger(
        self,
        view: RecordView,
        ledger: Sequence[tuple[str, str, str | None]],
        geometry: RecordGeometry,
        changed: set[TokenSpan],
    ) -> None:
        """Judge every applied replacement pair like a mask: one confusion count per occurrence of its original.

        Originals are deduplicated per record (first pair wins, as the scrubbers' single replacement pass does).
        A pair whose original still survives in the scrubbed text is `unapplied`, one whose original never occurs
        in the source text is `unlocated`; neither enters the precision. An occurrence over gold spills
        (`LEDGER_SPILL_KEY`) when it covers a clean word token that the rewrite `changed`.
        """
        seen: set[str] = set()
        for original, _, pii_type in ledger:
            folded = match_view(original).casefold()
            if folded in seen:
                continue
            seen.add(folded)
            if self._matcher.pattern(original).search(view.view) is not None:
                self.ledger_skipped[UNAPPLIED] += 1
                continue
            occurrences = list(self._matcher.finditer(view.text, original))
            if not occurrences:
                self.ledger_skipped[UNLOCATED] += 1
                continue
            pair_label = pii_type if pii_type else REPLACEMENT_LABEL
            for match in occurrences:
                start, end = match.span()
                gold_label = gold_label_under(geometry.typed_gold, geometry.ignored, start, end)
                self.ledger_confusion[(pair_label, gold_label)] += 1
                if gold_label not in UNTYPED_GOLD and any(
                    token in changed for token in clean_tokens_under(geometry, start, end)
                ):
                    self.ledger_spill[(pair_label, gold_label)] += 1

    def _add_diff(self, view: RecordView, geometry: RecordGeometry) -> set[TokenSpan]:
        """The source words the rewrite changed; a rewrite scrubber's record also judges each like a mask token.

        The inserted side of a `replace` opcode is the surrogate of the source words it replaces and is not a
        detection of its own; a pure `insert` is judged by the point it lands on and has no source characters, so
        it enters `word_confusion` only. Words are compared case-insensitively, so a re-cased word (`Mary` ->
        `MARY`) is no change. A masker record whose masks failed to align judges nothing: it has no detections the
        precision could be read on.
        """
        source_words = list(WORD_RE.finditer(view.text))
        opcodes = difflib.SequenceMatcher(
            None,
            [match.group().casefold() for match in source_words],
            [match.group().casefold() for match in WORD_RE.finditer(view.scrubbed)],
            autojunk=False,
        ).get_opcodes()
        changed: set[TokenSpan] = set()
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                continue
            for word in source_words[i1:i2]:
                start, end = word.span()
                changed.add((start, end))
                if self._diff:
                    self.word_confusion[
                        (WORD_LABEL, gold_label_under(geometry.typed_gold, geometry.ignored, start, end))
                    ] += 1
            if self._diff and tag == "insert":
                position = source_words[i1 - 1].end() if i1 else 0
                if touches_span(geometry.typed_gold, position) or touches_span(geometry.ignored, position):
                    self.diff_skipped[INSERTED_AT_GOLD] += j2 - j1
                else:
                    self.word_confusion[(WORD_LABEL, NO_GT_TYPE)] += j2 - j1
        return changed

    def _add_anonymizer(self, record: Mapping[str, object], status: str, gold: Sequence[GoldSpan]) -> None:
        self.anonymizer_records += 1
        self.status_counts[status] += 1
        pairs = parse_replacements(record.get(REPLACEMENTS_COLUMN))
        self.pairs_total += len(pairs)
        identity = [original for original, replacement in pairs if original == replacement]
        self.identity_pairs += len(identity)
        self.unmatched_total += int(record.get(UNMATCHED_COLUMN) or 0)
        originals = [original for original, replacement in pairs if original != replacement]
        outcome_by_value: dict[tuple[str, str], str] = {}
        for label, _, _, value in gold:
            key = (label, value)
            if key not in outcome_by_value:
                outcome_by_value[key] = replacement_outcome(self._matcher, value, originals, identity)
            self.replacement_outcomes[(label, outcome_by_value[key])] += 1

    def result(self) -> dict:
        anonymizer = None
        if self.anonymizer_records:
            anonymizer = {
                "records": self.anonymizer_records,
                "status_counts": dict(self.status_counts),
                "pairs_total": self.pairs_total,
                "identity_pairs": self.identity_pairs,
                "unmatched_total": self.unmatched_total,
                "replacement_outcomes": _joined(self.replacement_outcomes),
            }
        return {
            "records": self.records,
            "records_with_gold": self.records_with_gold,
            "gold_spans": self.gold_spans,
            "n_masks": self.n_masks,
            "track_records": dict(self.track_records),
            "span_outcomes": _joined(self.span_outcomes),
            UNTOUCHED_KEY: _joined(self.untouched_spans),
            CHAR_GOLD_KEY: dict(self.char_gold),
            CHAR_FULL_KEY: dict(self.char_full),
            CHAR_REMOVED_KEY: dict(self.char_removed),
            "exact_boundary": dict(self.exact_boundary),
            "gold_confusion": _joined(self.gold_confusion),
            "mask_confusion": _joined(self.mask_confusion),
            "ledger_confusion": _joined(self.ledger_confusion),
            "ledger_skipped": dict(self.ledger_skipped),
            "word_confusion": _joined(self.word_confusion),
            "diff_skipped": dict(self.diff_skipped),
            MASK_SPILL_KEY: _joined(self.mask_spill),
            LEDGER_SPILL_KEY: _joined(self.ledger_spill),
            MASK_CHARS_KEY: _joined(self.mask_chars),
            WORD_CHARS_KEY: _joined(self.word_chars),
            TOKEN_CONFUSION_KEY: _joined(self.token_confusion),
            TOKEN_OUTCOMES_KEY: _joined(self.token_outcomes),
            TOKENS_KEY: self.tokens,
            "gold_anchor": _joined(self.gold_anchor),
            "group_outcomes": _joined(self.group_outcomes),
            "anonymizer": anonymizer,
            "radar": self._radar.result() if self._radar is not None else None,
            "examples": _joined(self.examples),
        }


def evaluate_benchmark_file(path: Path, *, max_examples: int | None = MAX_EXAMPLES) -> dict:
    """Record-type and span-level statistics of one scrubbed benchmark file, from a single pass."""
    path = Path(path)
    benchmark = path.parent.name
    classified = classify_benchmark_dir(benchmark)
    if classified is None:
        raise ValueError(f"{path} is not under a benchmark directory (known: {EVAL_BENCHMARK_NAMES})")
    dataset, data_type = classified
    _, scrubber = split_scrubbed_stem(path)
    record_accumulator = ScrubbedFileAccumulator(path, max_examples=max_examples)
    span_accumulator = SpanAccumulator(benchmark, scrubber=scrubber, max_examples=max_examples)
    for record in read_jsonl(path):
        anchored, changes = anchor_record(record, benchmark)
        view = record_accumulator.add(anchored)
        if view is not None:
            span_accumulator.gold_anchor.update(changes)
            span_accumulator.add(view)
    return {
        "benchmark": benchmark,
        "dataset": dataset,
        "data_type": data_type,
        "scrubber": scrubber,
        "file": str(path),
        "record_eval": record_accumulator.result(
            dataset=dataset, data_type=data_type, scrubber=scrubber, file=str(path)
        ),
        "span_eval": span_accumulator.result(),
    }


# --- Discovery and cache ------------------------------------------------------------------------------


def benchmark_files(
    benchmarks: Iterable[str] = EVAL_BENCHMARK_NAMES,
    *,
    scrubbed_dir: Path = SCRUBBED_DIR,
) -> list[Path]:
    """Every scrubbed benchmark file on disk, in name order; absent (benchmark, scrubber) pairs are simply missing."""
    return sorted(path for name in benchmarks for path in (scrubbed_dir / name).glob(SCRUBBED_GLOB))


_line_counts: dict[str, list[int]] | None = None


def _load_line_counts() -> dict[str, list[int]]:
    """The memo file as `path -> [size, mtime_ns, lines]`; an unreadable memo simply starts empty."""
    global _line_counts
    if _line_counts is None:
        try:
            loaded = json.loads(LINE_COUNT_CACHE.read_text())
        except (OSError, ValueError):
            loaded = {}
        _line_counts = loaded if isinstance(loaded, dict) else {}
    return _line_counts


def _store_line_counts(counts: Mapping[str, list[int]]) -> None:
    # A memo that cannot be written costs a recount, never a wrong answer.
    try:
        LINE_COUNT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        temporary = LINE_COUNT_CACHE.with_suffix(f".{os.getpid()}{PARTIAL_SUFFIX}")
        temporary.write_text(json.dumps(counts, sort_keys=True))
        temporary.replace(LINE_COUNT_CACHE)
    except OSError:
        pass


def count_lines(path: Path) -> int:
    """Newline count, memoised on the file's `(size, mtime_ns)` so rewrites still force a recount."""
    stat = path.stat()
    stamp = [stat.st_size, stat.st_mtime_ns]
    key = str(path.resolve())
    counts = _load_line_counts()
    cached = counts.get(key)
    if cached is not None and list(cached[:2]) == stamp:
        return int(cached[2])
    lines = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(LINE_COUNT_CHUNK):
            lines += chunk.count(b"\n")
    counts[key] = [*stamp, lines]
    _store_line_counts(counts)
    return lines


def expected_documents(path: Path) -> int | None:
    spec = SPEC_BY_NAME.get(path.parent.name)
    return spec.expected_documents if spec is not None else None


def is_complete(path: Path) -> bool:
    """Whether a scrub output holds every document; a file still being written has fewer rows."""
    expected = expected_documents(path)
    return expected is None or count_lines(path) == expected


def cache_path_for(scrubbed_path: Path, cache_dir: Path = BENCHMARK_EVAL_DIR) -> Path:
    _, scrubber = split_scrubbed_stem(scrubbed_path)
    return cache_dir / f"{scrubbed_path.parent.name}.{scrubber}{CACHE_SUFFIX}"


def source_stamp(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"path": str(path), "mtime_ns": stat.st_mtime_ns, "size": stat.st_size}


def is_cached(scrubbed_path: Path, *, cache_dir: Path = BENCHMARK_EVAL_DIR) -> bool:
    """Whether a current cached result exists for a scrubbed file, judged from the cache header alone.

    The result part of a cache file runs to tens of MB for the large benchmarks, so a status check must not parse it.
    """
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    if not cache_path.exists():
        return False
    with open(cache_path, "rb") as handle:
        head = handle.read(CACHE_HEADER_BYTES).decode("utf-8", errors="ignore")
    cut = head.find(f', "{CACHE_RESULT_KEY}": ')
    if cut < 0:
        return False
    header = json.loads(head[:cut] + "}")
    return (
        header.get("eval_version") == EVAL_VERSION
        and header.get("data_universe") == DATA_UNIVERSE
        and header.get("source") == source_stamp(scrubbed_path)
    )


def load_cached(scrubbed_path: Path, *, cache_dir: Path = BENCHMARK_EVAL_DIR) -> dict | None:
    """The cached result for a scrubbed file, or None when absent or stale."""
    if not is_cached(scrubbed_path, cache_dir=cache_dir):
        return None
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    return json.loads(cache_path.read_text(encoding="utf-8"))[CACHE_RESULT_KEY]


def evaluate_or_load(
    scrubbed_path: Path,
    *,
    cache_dir: Path = BENCHMARK_EVAL_DIR,
    force: bool = False,
    max_examples: int | None = MAX_EXAMPLES,
) -> dict:
    """Cached evaluation of one scrubbed benchmark file; recomputes when the source or the eval changed."""
    scrubbed_path = Path(scrubbed_path)
    if not force:
        cached = load_cached(scrubbed_path, cache_dir=cache_dir)
        if cached is not None:
            return cached
    stamp = source_stamp(scrubbed_path)
    result = evaluate_benchmark_file(scrubbed_path, max_examples=max_examples)
    payload = {
        "eval_version": EVAL_VERSION,
        "data_universe": DATA_UNIVERSE,
        "source": stamp,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        CACHE_RESULT_KEY: result,
    }
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = cache_path.with_name(cache_path.name + PARTIAL_SUFFIX)
    serialized = json.dumps(payload, ensure_ascii=False)
    partial_path.write_text(serialized, encoding="utf-8")
    os.replace(partial_path, cache_path)
    # Hand back the JSON form (integer dict keys become strings), so cache hits and misses look alike.
    return json.loads(serialized)[CACHE_RESULT_KEY]


def evaluate_or_load_many(
    scrubbed_paths: Iterable[Path],
    *,
    workers: int,
    cache_dir: Path = BENCHMARK_EVAL_DIR,
    force: bool = False,
    max_examples: int | None = MAX_EXAMPLES,
) -> list[dict]:
    """`evaluate_or_load` of every path, in order: cache hits read here, only the stale files go to a process pool.

    Mapping `evaluate_or_load` over a pool costs more than it saves once the caches are warm: every result (tens of
    megabytes for a Nemotron rewriter) is parsed in the worker, pickled, and unpickled here again. Reading the hits in
    the calling process halves the notebook's load cell.
    """
    paths = [Path(path) for path in scrubbed_paths]
    loaded: dict[int, dict] = {}
    if not force:
        for index, path in enumerate(paths):
            cached = load_cached(path, cache_dir=cache_dir)
            if cached is not None:
                loaded[index] = cached
    stale = [index for index in range(len(paths)) if index not in loaded]
    if stale:
        job = partial(evaluate_or_load, cache_dir=cache_dir, force=force, max_examples=max_examples)
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(stale)))) as pool:
            loaded.update(zip(stale, pool.map(job, [paths[index] for index in stale])))
    return [loaded[index] for index in range(len(paths))]


# --- Summaries over one span_eval dict -----------------------------------------------------------------


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def outcome_counts(span_eval: Mapping[str, object], track: str) -> dict[str, Counter]:
    """Per gold label `Counter(full, partial, missed)` on one track."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for key, count in span_eval["span_outcomes"].items():  # type: ignore[union-attr]
        key_track, label, outcome = split_key(key)
        if key_track == track:
            counts[label][outcome] += count
    return dict(counts)


def untouched_counts(span_eval: Mapping[str, object], track: str) -> Counter[str]:
    """Per gold label count of spans no identifying unit of which was removed on one track (`UNTOUCHED`)."""
    counts: Counter[str] = Counter()
    for key, count in span_eval[UNTOUCHED_KEY].items():  # type: ignore[union-attr]
        key_track, label = split_key(key)
        if key_track == track:
            counts[label] += count
    return counts


def _recalls(counts: Mapping[str, int], untouched: int) -> dict[str, float]:
    n = sum(counts.values())
    return {
        "n": n,
        **{outcome: counts.get(outcome, 0) for outcome in OUTCOMES},
        UNTOUCHED: untouched,
        TOUCHED: n - untouched,
        RECALL_STRICT: _ratio(counts.get(FULL, 0), n),
        RECALL_LENIENT: _ratio(counts.get(FULL, 0) + counts.get(PARTIAL, 0), n),
        RECALL_RELAXED: _ratio(n - untouched, n),
    }


def recall_by_label(span_eval: Mapping[str, object], track: str) -> dict[str, dict[str, float]]:
    """`n`, outcome / touched counts and strict / lenient / relaxed recall per gold label on one track.

    Strict counts `full` spans, lenient adds `partial`, relaxed counts every span with an identifying unit removed
    (`TOUCHED`); strict <= lenient <= relaxed by construction.
    """
    untouched = untouched_counts(span_eval, track)
    return {
        label: _recalls(counts, untouched.get(label, 0))
        for label, counts in outcome_counts(span_eval, track).items()
    }


def track_recall(span_eval: Mapping[str, object], track: str) -> dict[str, float]:
    """The pooled `recall_by_label` numbers of one track (`n`, outcome / touched counts, the three recalls)."""
    totals: Counter = Counter()
    for counts in outcome_counts(span_eval, track).values():
        totals.update(counts)
    return _recalls(totals, sum(untouched_counts(span_eval, track).values()))


def char_recall(span_eval: Mapping[str, object], *, mode: str = STRICT) -> float:
    """Covered token characters over the token characters of the gold spans on the primary track, in one reading.

    Strict counts the characters of the token pieces covered whole (`char_full`), relaxed every covered one
    (`char_removed`); see `CHAR_GOLD_KEY`.
    """
    _check_mode(mode)
    hits = span_eval[CHAR_FULL_KEY if mode == STRICT else CHAR_REMOVED_KEY]
    return _ratio(sum(hits.values()), sum(span_eval[CHAR_GOLD_KEY].values()))  # type: ignore[union-attr]


def _confusion_totals(confusion: Mapping[str, int]) -> tuple[int, int, int]:
    """`(tp, fp, ignored)` of a `(detection_label, gold_label)` confusion: any gold label under it is a hit."""
    tp = fp = ignored = 0
    for key, count in confusion.items():
        _, gold_label = split_key(key)
        if gold_label == NO_GT_TYPE:
            fp += count
        elif gold_label == IGNORED_GT_TYPE:
            ignored += count
        else:
            tp += count
    return tp, fp, ignored


def detection_confusion(
    span_eval: Mapping[str, object],
) -> tuple[Mapping[str, int], str | None, str]:
    """`(confusion, precision_source, recall_track)`: which detections a file's precision is judged on.

    A rewrite scrubber's applied replacement pairs whenever the file has a ledger (`ledger_confusion`: any gold
    label under the original is a hit); else the words its rewrite changed (`word_confusion`, privasis_cleaner);
    else the masks. Both rewriter sources pair with the primary-track recall: the value track on rewritten records
    and the aligned track on records returned unchanged, where every span is `missed`. That is at or below the
    plain value-track recall, whose search can fail to find a value in unchanged text and credit it. The ledger
    wins over masks because a rewriter occasionally emits a literal mask token, which would otherwise hijack the
    metric. Masks pair with the strict aligned recall. A file with no detections at all has source None.
    """
    ledger_confusion = span_eval.get("ledger_confusion") or {}
    if ledger_confusion:
        return ledger_confusion, PRECISION_FROM_REPLACEMENTS, PRIMARY_TRACK  # type: ignore[return-value]
    word_confusion = span_eval.get("word_confusion") or {}
    if word_confusion:
        return word_confusion, PRECISION_FROM_DIFF, PRIMARY_TRACK  # type: ignore[return-value]
    mask_confusion = span_eval["mask_confusion"]
    return mask_confusion, PRECISION_FROM_MASKS if mask_confusion else None, ALIGNED_TRACK  # type: ignore[return-value]


def detection_prf(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, float | str | None]:
    """Detection-level precision, recall and their F1, on the detections `detection_confusion` picks.

    `mode` (`MODES`) is the reading behind `tp` / `fp` / `precision` / `recall` / `f1`: strict moves the spilling hits
    (`MASK_SPILL_KEY`) from the true to the false positives and reads the strict recall, relaxed counts every hit and
    reads the relaxed recall. Both readings are always reported under their own names (`precision_strict`, ...).
    """
    _check_mode(mode)
    confusion, source, track = detection_confusion(span_eval)
    hits, fp, ignored = _confusion_totals(confusion)
    # The spilling hits over a real gold label (`kind_scope` remaps dropped kinds to IGNORED); none on the diff route.
    spill_key = SPILL_KEY_BY_SOURCE.get(source) if source is not None else None
    spill = span_eval[spill_key] if spill_key else {}
    spills = sum(count for key, count in spill.items() if split_key(key)[1] not in UNTYPED_GOLD)  # type: ignore[union-attr]
    precisions = {STRICT: _ratio(hits - spills, hits + fp), RELAXED: _ratio(hits, hits + fp)}
    recalls = track_recall(span_eval, track)
    recall_by_mode = {STRICT: recalls[RECALL_STRICT], RELAXED: recalls[RECALL_RELAXED]}
    f1_by_mode = {name: _f1(precisions[name], recall_by_mode[name]) for name in MODES}
    return {
        "tp": hits - spills if mode == STRICT else hits,
        "fp": fp + spills if mode == STRICT else fp,
        "spills": spills,
        "ignored": ignored,
        "precision": precisions[mode],
        PRECISION_STRICT: precisions[STRICT],
        PRECISION_RELAXED: precisions[RELAXED],
        "precision_source": source,
        "recall": recall_by_mode[mode],
        RECALL_STRICT: recall_by_mode[STRICT],
        RECALL_RELAXED: recall_by_mode[RELAXED],
        "f1": f1_by_mode[mode],
        F1_STRICT: f1_by_mode[STRICT],
        F1_RELAXED: f1_by_mode[RELAXED],
        "mode": mode,
    }


def mask_type_accuracy(span_eval: Mapping[str, object]) -> dict[str, float]:
    """Matched masks over all masks: a mask matches when its label names the identifier class of the gold span under it.

    Judged through the one-to-many `GT_KIND_BY_MASK_LABEL` table (`LOCATION` matches ADDRESS / CITY / ...). A mask
    over no gold span, an untyped `UNKNOWN` mask and a mask of the wrong class all fail; masks over `ignore_spans`
    are left out, as they are for precision.
    """
    matched = masks = 0
    for key, count in span_eval["mask_confusion"].items():  # type: ignore[union-attr]
        mask_label, gold_label = split_key(key)
        if gold_label == IGNORED_GT_TYPE:
            continue
        masks += count
        if gold_label != NO_GT_TYPE and is_equivalent(mask_label, gold_label):
            matched += count
    return {"masks": masks, "matched": matched, "accuracy": _ratio(matched, masks)}


def token_counts(span_eval: Mapping[str, object]) -> dict[str, int]:
    """The token-level totals of one file (see `TOKEN_CONFUSION_KEY`).

    `pii_tokens` are the tokens under gold spans, `token_strict` the fully covered ones (`masked`), `token_relaxed`
    the ones with any coverage; `tp` / `fp` / `ignored` are the tokens with coverage by the gold label under them (`tp`
    differs from `token_relaxed` through tokens under two gold spans, counted once per span, and through the tokens
    of a masker record whose masks failed to align, which has no detections to judge).
    """
    pii = strict_hits = relaxed_hits = 0
    for key, count in span_eval[TOKEN_OUTCOMES_KEY].items():  # type: ignore[union-attr]
        _, _, state = split_key(key)
        pii += count
        if state == TOKEN_MASKED:
            strict_hits += count
        if state != TOKEN_UNMASKED:
            relaxed_hits += count
    tp, fp, ignored = _confusion_totals(span_eval[TOKEN_CONFUSION_KEY])  # type: ignore[arg-type]
    return {
        TOKENS_KEY: int(span_eval[TOKENS_KEY]),  # type: ignore[call-overload]
        "pii_tokens": pii,
        TOKEN_STRICT: strict_hits,
        TOKEN_RELAXED: relaxed_hits,
        "tp": tp,
        "fp": fp,
        "ignored": ignored,
    }


def token_source(span_eval: Mapping[str, object]) -> str | None:
    """What masked a token in this file: the masks, or the word diff of a rewriter; None without token data."""
    if span_eval.get(TOKEN_OUTCOMES_KEY) is None:
        return None
    return PRECISION_FROM_DIFF if span_eval.get("word_confusion") else PRECISION_FROM_MASKS


def token_prf(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, float | str | None]:
    """Token-level precision, recall and F1 of one file (see `TOKEN_CONFUSION_KEY`).

    Precision = masked PII tokens / masked tokens, the same in both modes. `mode` (`MODES`) picks the recall behind
    `recall` / `f1` / `fn`: strict = fully covered PII tokens / PII tokens, relaxed = PII tokens with any coverage /
    PII tokens; both are always reported (`token_strict`, `token_relaxed`).
    """
    _check_mode(mode)
    counts = token_counts(span_eval)
    precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
    recalls = {name: _ratio(counts[name], counts["pii_tokens"]) for name in (TOKEN_STRICT, TOKEN_RELAXED)}
    hits_column = TOKEN_STRICT if mode == STRICT else TOKEN_RELAXED
    return {
        "tokens": counts[TOKENS_KEY],
        "pii_tokens": counts["pii_tokens"],
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["pii_tokens"] - counts[hits_column],
        "ignored": counts["ignored"],
        "precision": precision,
        "recall": recalls[hits_column],
        "mode": mode,
        **recalls,
        "f1": _f1(precision, recalls[hits_column]),
        "source": token_source(span_eval),
    }


def char_prf(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, float | str | None]:
    """Character-level precision, recall and F1 of one file (see `MASK_CHARS_KEY`).

    Precision = covered token characters on gold / covered token characters outside ignore spans, the covered
    characters being under the masks for a masker and in the changed words for a rewriter (`source`); the same in
    both modes. `mode` (`MODES`) picks the recall behind `recall` / `f1`: strict = characters of the token pieces
    covered whole, relaxed = every covered gold token character, over the gold token characters (`gold_chars`); both
    are always reported (`char_strict`, `char_relaxed`).
    """
    _check_mode(mode)
    recalls = {CHAR_STRICT: char_recall(span_eval, mode=STRICT), CHAR_RELAXED: char_recall(span_eval, mode=RELAXED)}
    chosen = recalls[CHAR_STRICT if mode == STRICT else CHAR_RELAXED]
    source = PRECISION_FROM_DIFF if span_eval.get(WORD_CHARS_KEY) else PRECISION_FROM_MASKS
    chars = span_eval[WORD_CHARS_KEY if source == PRECISION_FROM_DIFF else MASK_CHARS_KEY]
    tp, fp, ignored = _confusion_totals(chars)  # type: ignore[arg-type]
    precision = _ratio(tp, tp + fp)
    return {
        "gold_chars": sum(span_eval[CHAR_GOLD_KEY].values()),  # type: ignore[union-attr]
        "tp": tp,
        "fp": fp,
        "ignored": ignored,
        "precision": precision,
        "recall": chosen,
        "mode": mode,
        **recalls,
        "f1": _f1(precision, chosen),
        "source": source,
    }


def radar_summary(
    radar: Mapping[str, object],
    *,
    threshold: float | LabelThreshold = RADAR_DISTANCE_THRESHOLD,
) -> dict[str, float]:
    """Regeneration rate of a `radar` sub-result: judged spans whose surrogate is beyond the threshold from the value.

    Distance is the normalized Levenshtein distance stored per span in `radar.distances`; a kept value sits at 0 and
    an empty replacement at 1. Ambiguous spans (no recoverable surrogate) are not judged. `threshold` is one number or
    a per-label rule (`calibration.resolver` bound to the file's benchmark); `categorical_share` is the share of judged
    spans whose label fell under `CHANGED_OR_NOT_THRESHOLD`.
    """
    judged = regenerated = changed_or_not = 0
    for key, count in radar["distances"].items():  # type: ignore[union-attr]
        label, distance = split_key(key)
        cutoff = threshold(label) if callable(threshold) else threshold
        judged += count
        if float(distance) > cutoff:
            regenerated += count
        if cutoff == CHANGED_OR_NOT_THRESHOLD:
            changed_or_not += count
    return {
        "n": radar["spans"],
        "judged": judged,
        "regeneration_rate": _ratio(regenerated, judged),
        "categorical_share": _ratio(changed_or_not, judged),
    }


# --- DataFrames over many results -----------------------------------------------------------------------


def _keys(result: Mapping[str, object]) -> dict[str, object]:
    scrubber = str(result["scrubber"])
    return {
        **{col: result[col] for col in FRAME_KEY_COLS},
        "base_scrubber": base_scrubber(scrubber),
        "threshold": presidio_threshold(scrubber),
        "rewrite": is_rewrite_scrubber(scrubber),
    }


def file_frame(
    results: Iterable[Mapping[str, object]],
    *,
    radar_threshold: float | ThresholdResolver = RADAR_DISTANCE_THRESHOLD,
    mode: str = STRICT,
) -> pd.DataFrame:
    """One row per (benchmark, scrubber): recall, precision, F1 on three levels, type accuracy, regeneration rate.

    `radar_threshold` is one number or a `(benchmark, label) -> threshold` rule (`calibration.resolver`). `mode`
    (`MODES`) is the reading behind `recall` / `precision` / `f1` / `token_recall` / `token_f1` / `char_recall` /
    `char_f1`; both readings are reported alongside, and `char_precision` is the same in both.
    """
    rows = []
    for result in results:
        span_eval = result["span_eval"]
        prf = detection_prf(span_eval, mode=mode)
        tokens = token_prf(span_eval, mode=mode)
        chars = char_prf(span_eval, mode=mode)
        types = mask_type_accuracy(span_eval)
        threshold = (
            partial(radar_threshold, str(result["benchmark"])) if callable(radar_threshold) else radar_threshold
        )
        radar = radar_summary(span_eval["radar"], threshold=threshold) if span_eval.get("radar") else None
        keys = _keys(result)
        rows.append(
            {
                **keys,
                "records": span_eval["records"],
                "gold_spans": span_eval["gold_spans"],
                "n_masks": span_eval["n_masks"],
                "aligned_share": _ratio(span_eval["track_records"].get(ALIGNED_TRACK, 0), span_eval["records"]),
                "mode": prf["mode"],
                "recall": prf["recall"],
                RECALL_STRICT: prf[RECALL_STRICT],
                RECALL_RELAXED: prf[RECALL_RELAXED],
                "precision": prf["precision"],
                PRECISION_STRICT: prf[PRECISION_STRICT],
                PRECISION_RELAXED: prf[PRECISION_RELAXED],
                "precision_source": prf["precision_source"],
                "f1": prf["f1"],
                F1_STRICT: prf[F1_STRICT],
                F1_RELAXED: prf[F1_RELAXED],
                "tp": prf["tp"],
                "fp": prf["fp"],
                "spills": prf["spills"],
                "token_recall": tokens["recall"],
                TOKEN_STRICT: tokens[TOKEN_STRICT],
                TOKEN_RELAXED: tokens[TOKEN_RELAXED],
                "token_precision": tokens["precision"],
                "token_f1": tokens["f1"],
                "token_tp": tokens["tp"],
                "token_fp": tokens["fp"],
                "token_fn": tokens["fn"],
                "token_source": tokens["source"],
                "pii_tokens": tokens["pii_tokens"],
                "tokens": tokens["tokens"],
                "char_recall": chars["recall"],
                CHAR_STRICT: chars[CHAR_STRICT],
                CHAR_RELAXED: chars[CHAR_RELAXED],
                "char_precision": chars["precision"],
                "char_f1": chars["f1"],
                "char_tp": chars["tp"],
                "char_fp": chars["fp"],
                "char_source": chars["source"],
                "gold_chars": chars["gold_chars"],
                # A rewriter has no mask labels; the odd literal `[MASKED_*]` token it emits is not a type call.
                "type_accuracy": math.nan if keys["rewrite"] else types["accuracy"],
                "masks_matched": types["matched"],
                "regeneration_rate": radar["regeneration_rate"] if radar else math.nan,
                "spans_judged": radar["judged"] if radar else 0,
                "categorical_share": radar["categorical_share"] if radar else math.nan,
                "mean_len_ratio": result["record_eval"]["mean_len_ratio"],
                "file": result["file"],
            }
        )
    return pd.DataFrame(rows)


def label_recall_frame(results: Iterable[Mapping[str, object]], track: str = PRIMARY_TRACK) -> pd.DataFrame:
    rows = [
        {**_keys(result), "label": label, **stats}
        for result in results
        for label, stats in recall_by_label(result["span_eval"], track).items()
    ]
    return pd.DataFrame(rows)
