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
from pandas.api.types import is_numeric_dtype

from ..common.env import DATA_UNIVERSE
from ..common.jsonl import read_jsonl
from ..common.paths import BENCHMARK_EVAL_DIR, SCRUBBED_DIR, split_scrubbed_stem
from ..common.scrubber_names import (
    base_scrubber,
    is_rewrite_scrubber,
    presidio_threshold,
)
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
from . import gold_anchor as anchor
from .gold_anchor import AnchorChanges, anchor_record
from .labels import (
    TYPEABLE_GOLD_LABELS,
    is_equivalent,
)
from .radar import (
    RADAR_DISTANCE_THRESHOLD,
    RadarAccumulator,
    SurrogateSink,
    ledger_of,
)
from .units import (
    DIGIT_KINDS,
    MIN_DIGIT_BODY,
    ScrubbedIndex,
    covered_verdict,
    digit_body,
    identifying_units,
    mask_flags,
    surviving_units,
    units_verdict,
)
from .registry import (
    EVAL_BENCHMARK_NAMES,
    NEMOTRON_TEST,
    PII_MASKING_300K_VALIDATION,
    PRIVASIS_ZERO_HARD,
    PRIVASIS_ZERO_VANILLA,
    REDACT_FULL,
    SINGLE_PERSON_BENCHMARKS,
    SPEC_BY_NAME,
    SPY_LEGAL,
    SPY_MEDICAL,
    classify_benchmark_dir,
)

# Bump when the accumulator logic changes; cached results with another version are recomputed.
# 2: `radar` sub-result (what the rewrite scrubbers left in place of each gold span).
# 3: `ledger_confusion` / `ledger_skipped` (replacement-pair precision of the rewrite scrubbers).
# 4: `radar` surrogate counters (`surrogates`, `surrogate_docs`, `relations`, `ledger_replacements`) for the
#    variety analysis.
# 5: `same_doc_value` relation.
# 6: `word_confusion` / `diff_skipped` (word-level diff precision of the rewriters, the only one privasis_cleaner has).
# 7: `radar.distances` (normalized Levenshtein value-vs-surrogate histogram behind the regeneration rate).
# 8: Privasis gold spans lose their ``Label: `` prefix before scoring (`gold_prefix.strip_record_prefixes`).
# 9: every gold span re-anchored onto its value (`gold_anchor.anchor_record`): leading words / honorifics / edge
#    punctuation cut, structured kinds (AGE, DOB, EMAIL, PHONE, ...) extracted; `gold_anchor` change counts.
# 10: `untouched_spans` (gold spans that survive character-for-character) behind the relaxed recall.
# 11: a gold span that annotates a partial disclosure rather than the identifier (REDACT's ``**** 4821`` under
#     CREDIT_CARD) is retired into `ignore_spans` (`gold_anchor.annotates_partial_disclosure`).
# 12: every gold span's label re-derived from `source_label` through the current taxonomy (`gold_label`), so
#     pii-masking-300k's generic DATE spans leave DOB; `relabelled` change class in `gold_anchor`.
# 13: gold spans that annotate no personal data are retired into `ignore_spans` (`gold_sensitivity`): 300k house
#     numbers and states, Privasis CITY and non-postal ADDRESS, REDACT birthplace phrases, incomplete DOBs; `non_pii`
#     change class in `gold_anchor`.
# 14: `token_outcomes` / `token_confusion` / `tokens`: the token-level reading (every `\w+` token of the source text
#     is one unit; a PII token is one that overlaps a gold span, a masked token one the scrubber changed).
# 15: one strict / relaxed switch (`MODES`) over span precision, span recall and token recall: `mask_spill` /
#     `ledger_spill` (detections over gold that also touch a clean word token, the strict false positives),
#     `token_outcomes` gains the `partial` coverage state and the full-coverage span verdict, and the character
#     level (`mask_chars` / `word_chars`, `char_gold` / `char_removed`) replaces `gold_chars` / `covered_chars`.
# 16: the value track reads tokens and characters through pseudo-masks -- the source words the diff changed merged
#     with every gold span whose value is gone -- and takes the span's value outcome as its token verdict
#     (`_add_value_track`), so a surrogate that shares a word with the value (`gmail.com` -> `icloud.com`) no longer
#     leaves a `partial` span; `char_full` (characters of fully removed spans) carries the strict character recall
#     and `char_removed` becomes the relaxed one; a masker record whose masks failed to align enters the token level.
# 17: the span level scores *disclosure*: every gold span is judged on its identifying units (`units.py`: the local
#     part of an e-mail, the tokens of a name, the digits of a number; `gmail.com`, `Street` or `Dr` are none) with one
#     rule for a mask and for a surrogate -- `full` when every unit is removed, `missed` when none is, `partial`
#     between -- so `daniel@gmail.com -> willard@gmail.com` and `[EMAIL]@gmail.com` are both `full` and
#     `daniel@icloud.com` is `missed`; the relaxed reading counts the spans that are not `missed`. The token and
#     character levels score the *edit* alone: the pseudo-masks are gone, a rewriter's token is covered only when the
#     (case-insensitive) word diff changed it, the strict token recall counts fully covered tokens whatever the span
#     verdict, and both levels count the characters of word tokens only, so a mask and a surrogate over the same words
#     score the same.
# 18: the address units narrow to the street name: the capitalised tokens of the street segment minus street-type
#     words, directionals, particles, generic address and dwelling vocabulary and locality words; numbers are no unit
#     (a house number is too short to search for, a postcode is locality like the town). The first cut (17: every
#     alphabetic token and every three-digit number of the address) read `County`, `Basement`, `Portugal` or a stray
#     `208` as leaks and cost the rewriters 20-60 points of ADDRESS recall for surrogates that had changed the street
#     and kept the town.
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

FULL = "full"
PARTIAL = "partial"
MISSED = "missed"
OUTCOMES = (FULL, PARTIAL, MISSED)
# The relaxed reading of a gold span: `touched` when at least one identifying unit of it was removed (or, under
# masks, covered in part), `untouched` when none was -- since EVAL_VERSION 17 exactly the `missed` spans: the value
# or every unit of it survives, the masks sit on separators only, or they sit elsewhere. A re-cased name or a
# regrouped phone number is untouched: nothing identifying went away. The counter keeps its old name so that the
# notebook and older caches read the same way.
TOUCHED = "touched"
UNTOUCHED = "untouched"
UNTOUCHED_KEY = "untouched_spans"
# The two readings every level is scored in, one switch (`MODES`) for span recall, span precision and token recall.
# `strict` follows the OpenAI Privacy Filter eval and PII-TRACE's span containment: a gold span is a hit only when
# every identifying unit of it is removed (`full`), a detection only when it lies inside the gold (see
# `MASK_SPILL_KEY`), a token only when fully covered. `relaxed` is PII-TRACE's span overlap: a gold span with at
# least one unit removed (`full` or `partial`), any overlap of a detection with gold, any coverage of a token.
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
RECALL_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: RECALL_STRICT, RELAXED: RECALL_RELAXED})
PRECISION_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: PRECISION_STRICT, RELAXED: PRECISION_RELAXED})
F1_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: F1_STRICT, RELAXED: F1_RELAXED})
# The per-label hit count column of `recall_by_label` behind each mode, for tables that pool spans first.
HITS_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: FULL, RELAXED: TOUCHED})

ALIGNED_TRACK = "aligned"
VALUE_TRACK = "value"
PRIMARY_TRACK = "primary"
TRACKS = (ALIGNED_TRACK, VALUE_TRACK, PRIMARY_TRACK)

# Replacement-list outcomes of the anonymizers, per gold value.
HANDLED_FULL = "handled_full"
HANDLED_PARTIAL = "handled_partial"
IDENTITY_ONLY = "identity_only"
UNHANDLED = "unhandled"
REPLACEMENT_OUTCOMES = (HANDLED_FULL, HANDLED_PARTIAL, IDENTITY_ONLY, UNHANDLED)
MIN_PARTIAL_ORIGINAL_LEN = 3

# Replacement-pair precision of the rewrite scrubbers: each applied ledger pair is judged like a mask token.
# Pairs without a claimed type (the anonymizers) carry this label; openpipe_radar pairs carry their `pii_type`.
REPLACEMENT_LABEL = "REPLACEMENT"
# Pairs excluded from precision: the original never occurs in the source text, or still survives in the output.
UNLOCATED = "unlocated"
UNAPPLIED = "unapplied"
LEDGER_SKIPS = (UNLOCATED, UNAPPLIED)
PRECISION_FROM_MASKS = "masks"
PRECISION_FROM_REPLACEMENTS = "replacements"
PRECISION_FROM_DIFF = "diff"

WORD_LABEL = "WORD"
WORD_RE = re.compile(r"\w+")
INSERTED_AT_GOLD = "inserted_at_gold"
UNTYPED_GOLD = frozenset({NO_GT_TYPE, IGNORED_GT_TYPE})

# Strict span precision (EVAL_VERSION 15). A detection over gold *spills* when it also touches a clean word token: a
# `WORD_RE` token of the source text under no gold span and no ignore span. Whitespace and punctuation are no
# tokens, so one mask over adjacent gold fragments (street, city, zip) is contained, while a mask over `Age 34` for
# the gold `34` spills on `Age`. A spilling detection is a relaxed hit and a strict false positive. The counters hold
# the spilling subset of the hits of `mask_confusion` / `ledger_confusion`, keyed the same way. A ledger occurrence
# spills only through a clean token the word diff actually changed (the pair's original is the model's claim, the
# diff is what happened: `Dear Mary Jones -> Dear Ann Smith` leaves `Dear` alone); a changed word is itself a token
# and never spills, so the diff route reads the same in both modes.
MASK_SPILL_KEY = "mask_spill"
LEDGER_SPILL_KEY = "ledger_spill"
SPILL_KEY_BY_SOURCE: Mapping[str, str | None] = MappingProxyType(
    {PRECISION_FROM_MASKS: MASK_SPILL_KEY, PRECISION_FROM_REPLACEMENTS: LEDGER_SPILL_KEY, PRECISION_FROM_DIFF: None}
)
# Examples bucket of the spilling detections (`track|label|spill`), next to the outcome buckets.
SPILL = "spill"

# Character level (EVAL_VERSION 15, strict / relaxed EVAL_VERSION 16, word characters EVAL_VERSION 17; PII-TRACE's
# primary metric, read over the characters of `WORD_RE` tokens). Whitespace and punctuation carry no personal
# information and are no unit on any level: a mask over `Mary Jones` and a surrogate `Alex Carter` both remove the
# nine characters of the two words. The precision side is mode-free: `mask_chars` / `word_chars` count the token
# characters under the masks / under the words a rewriter changed by the gold label beneath each character (`NONE` =
# a false-positive character, `IGNORED` excluded), keyed `detection_label|gold_label` like the confusions; the ledger
# is a claim, not characters, and has no counter. The recall side is `{label: chars}` on the primary track: `char_gold`
# the token characters of the gold spans, `char_removed` the covered ones (relaxed), `char_full` those of the token
# pieces covered whole (strict: a half-covered token credits nothing there). The span verdict plays no part: the
# character level reads the edit, the span level the disclosure.
MASK_CHARS_KEY = "mask_chars"
WORD_CHARS_KEY = "word_chars"
CHAR_GOLD_KEY = "char_gold"
CHAR_FULL_KEY = "char_full"
CHAR_REMOVED_KEY = "char_removed"
CHAR_STRICT = "char_strict"
CHAR_RELAXED = "char_relaxed"
# The character hit-count column behind each mode.
CHAR_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: CHAR_STRICT, RELAXED: CHAR_RELAXED})

# Token-level reading (EVAL_VERSION 14, coverage states EVAL_VERSION 15, the edit alone EVAL_VERSION 17), next to
# the span-level one. Every `WORD_RE` token of the source text is one unit. A token is *PII* when it overlaps a gold
# span, *ignored* when it overlaps an ignore span and no gold span, *clean* otherwise. Its *coverage* is the fraction
# of its characters under the scrubber's detections: the aligned masks, or on the value track the source words the
# word diff of `_add_diff` puts in a `replace` / `delete` opcode (compared case-insensitively; inserted words are no
# source token and never count). There is no pseudo-mask: a surrogate that keeps the `com` of an e-mail leaves that
# token uncovered -- the token level says how much of the text was altered, the span level whether the person is
# still identifiable, and the two disagree on purpose. `token_confusion` is keyed `detection_label|gold_label` like
# `mask_confusion` and counts every token with coverage: the ones over `NO_GT_TYPE` are the token-level false
# positives, the others the masked PII tokens (a masker record whose masks failed to align has no detections to
# judge and enters the recall side only). `token_outcomes` is keyed `label|outcome|state` and counts the PII tokens
# of every gold span: `state` is the token's own coverage (`masked` = all of it, `partial` = some, `unmasked` = none)
# and `outcome` the span's verdict, kept for the per-verdict breakdown. Strict token recall counts the `masked`
# tokens, relaxed the tokens with any coverage; neither is gated by the span verdict.
TOKEN_CONFUSION_KEY = "token_confusion"
TOKEN_OUTCOMES_KEY = "token_outcomes"
TOKENS_KEY = "tokens"
TOKEN_MASKED = "masked"
TOKEN_PARTIAL = "partial"
TOKEN_UNMASKED = "unmasked"
TOKEN_STRICT = "token_strict"
TOKEN_RELAXED = "token_relaxed"
# The token hit-count column behind each mode.
TOKEN_BY_MODE: Mapping[str, str] = MappingProxyType({STRICT: TOKEN_STRICT, RELAXED: TOKEN_RELAXED})
TOKENS_FROM_MASKS = PRECISION_FROM_MASKS
TOKENS_FROM_DIFF = PRECISION_FROM_DIFF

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

SPAN_GROUP_FIELDS = (
    "section",
    "sanitization_option",
    "disclosed",
    "disclosure_form",
    "sensitivity_tier",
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


def dominant_mask_label(
    masks: Sequence[tuple[str, int, int]], start: int, end: int
) -> str | None:
    """Label of the mask overlapping `[start, end)` the most (earliest wins ties), None when uncovered."""
    return overlapping_pii_type(masks, start, end)


def nested_value(record: Mapping[str, object], path: Sequence[str]) -> object | None:
    node: object = record
    for key in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def record_groups(
    record: Mapping[str, object], benchmark: str
) -> list[tuple[str, str]]:
    """`(field, value)` breakdown axes of one record; missing or null fields are skipped."""
    groups: list[tuple[str, str]] = []
    for path in GROUP_FIELDS_BY_BENCHMARK.get(benchmark, ()):
        value = nested_value(record, path)
        if value is not None and value != "":
            groups.append((path[-1], str(value)))
    return groups


def span_groups(span: Mapping[str, object]) -> list[tuple[str, str]]:
    return [
        (field, str(span[field]))
        for field in SPAN_GROUP_FIELDS
        if span.get(field) is not None
    ]


class ValueVerdict(NamedTuple):
    """A gold value's verdict on the value track: the outcome, the units that survived, and whether the whole value did."""

    outcome: str
    survivors: tuple[str, ...]
    leaked: bool


def value_leaked(matcher: ValueMatcher, view: str, index: ScrubbedIndex, label: str, value: str) -> bool:
    """Whether `value` survives whole in the scrubbed text (`view` = `match_view(scrubbed)`), boundary-guarded.

    The numeric kinds (`units.DIGIT_KINDS`) also survive through their digit body whatever the grouping: `index` is
    the `ScrubbedIndex` of the view, so `+49 (170) 123-4567` and `326_874_5772` still leak `+49 170 1234567` and
    `326-874-5772`.
    """
    if matcher.pattern(value).search(view) is not None:
        return True
    if label in DIGIT_KINDS:
        body = digit_body(value)
        return len(body) >= MIN_DIGIT_BODY and index.contains_body(body)
    return False


def value_verdict(
    matcher: ValueMatcher, scrubbed: str, view: str, index: ScrubbedIndex, label: str, value: str
) -> ValueVerdict:
    """The value-track verdict of one gold value (see `units.identifying_units`).

    `missed` when the value or every identifying unit of it survives in the scrubbed text, `full` when no unit does,
    `partial` in between; a kind without units is `full` exactly when the value is gone.
    """
    leaked = value_leaked(matcher, view, index, label, value)
    units = identifying_units(label, value)
    verdict = units_verdict(leaked, units, surviving_units(matcher, scrubbed, index, units))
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


def _targets(
    matcher: ValueMatcher, value: str, folded_value: str, original: str
) -> bool:
    """Whether a replacement pair's `original` names the gold value or a superstring of it."""
    return match_view(original).casefold() == folded_value or matcher.contains(
        original, value
    )


def _targets_part(matcher: ValueMatcher, value: str, original: str) -> bool:
    return len(original) >= MIN_PARTIAL_ORIGINAL_LEN and matcher.contains(
        value, original
    )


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
        _targets(matcher, value, folded, original)
        or _targets_part(matcher, value, original)
        for original in identity_originals
    ):
        return IDENTITY_ONLY
    return UNHANDLED


def context_window(
    text: str, start: int, end: int, *, chars: int = CONTEXT_CHARS
) -> str:
    return text[max(0, start - chars) : end + chars]


TypedSpan = tuple[str, int, int]
# `(sample_id, label, value, outcome)` of every gold span on the primary track, for callers that need the
# values behind the counts (the blind-MIA populations).
SpanSink = Callable[[str, str, str, str], None]


def _typed_spans(
    view: RecordView, gold: Sequence[GoldSpan]
) -> tuple[list[TypedSpan], list[TypedSpan]]:
    """`(gold, ignored)` label-bearing spans of one record, the shape `overlapping_pii_type` consumes."""
    typed_gold = [(label, start, end) for label, start, end, _ in gold]
    ignored = [
        (label, start, end)
        for label, start, end, _ in gold_spans_of(
            {"spans": view.record.get("ignore_spans") or []}
        )
    ]
    return typed_gold, ignored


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


TokenSpan = tuple[int, int]


def word_spans(text: str) -> list[TokenSpan]:
    """`(start, end)` of every `WORD_RE` token of `text`, in order."""
    return [match.span() for match in WORD_RE.finditer(text)]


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
    typed_gold, ignored = _typed_spans(view, gold)
    tokens = word_spans(view.text)
    starts = [start for start, _ in tokens]
    covered: set[TokenSpan] = set()
    for _, start, end in (*typed_gold, *ignored):
        covered.update(tokens_overlapping(tokens, starts, start, end))
    clean = [token for token in tokens if token not in covered]
    return RecordGeometry(typed_gold, ignored, tokens, starts, clean, [start for start, _ in clean])


def spills_over(geometry: RecordGeometry, start: int, end: int) -> bool:
    """Whether a detection over `[start, end)` touches a clean word token (see `MASK_SPILL_KEY`)."""
    return bool(tokens_overlapping(geometry.clean, geometry.clean_starts, start, end))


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
    for _, span_start, span_end in ignored:
        lo, hi = max(span_start, start) - start, min(span_end, end) - start
        if hi > lo:
            labels[lo:hi] = [IGNORED_GT_TYPE] * (hi - lo)
    # Later spans first, so the earliest gold span has the last word where two of them nest.
    for label, span_start, span_end in reversed(typed_gold):
        lo, hi = max(span_start, start) - start, min(span_end, end) - start
        if hi > lo:
            labels[lo:hi] = [label] * (hi - lo)
    return Counter(labels)


def token_parts(geometry: RecordGeometry, start: int, end: int) -> list[TokenSpan]:
    """The pieces of `[start, end)` that lie on word tokens: every overlapping token clipped to the interval.

    Whitespace and punctuation carry no personal information, so the character level counts token characters only
    (see `CHAR_GOLD_KEY`): a mask and a surrogate over the same words then score the same characters.
    """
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
            RadarAccumulator(
                self._matcher, max_examples=max_examples, surrogate_sink=surrogate_sink
            )
            if scrubber is not None and is_rewrite_scrubber(scrubber)
            else None
        )
        self.records = 0
        self.records_with_gold = 0
        self.gold_spans = 0
        self.n_masks = 0
        self.track_records: Counter[str] = Counter()
        self.span_outcomes: Counter[tuple[str, str, str]] = Counter()
        # `(track, label)` counts of the `missed` gold spans (`UNTOUCHED`: no identifying unit removed).
        self.untouched_spans: Counter[tuple[str, str]] = Counter()
        # Character level (see `CHAR_GOLD_KEY`): token characters of the gold spans, those of the token pieces covered
        # whole and the covered ones per label, primary track.
        self.char_gold: Counter[str] = Counter()
        self.char_full: Counter[str] = Counter()
        self.char_removed: Counter[str] = Counter()
        self.exact_boundary: Counter[str] = Counter()
        self.gold_confusion: Counter[tuple[str, str]] = Counter()
        self.mask_confusion: Counter[tuple[str, str]] = Counter()
        # Strict precision (see `MASK_SPILL_KEY`): the spilling subset of the mask / ledger hits.
        self.mask_spill: Counter[tuple[str, str]] = Counter()
        self.ledger_spill: Counter[tuple[str, str]] = Counter()
        # Character precision (see `MASK_CHARS_KEY`): characters under the masks / of the changed words by gold label.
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
        # Token-level reading: `(detection_label, gold_label)` of every masked token, `(label, outcome, masked)` of
        # every PII token, and the token total of the file (see `TOKEN_CONFUSION_KEY`).
        self.token_confusion: Counter[tuple[str, str]] = Counter()
        self.token_outcomes: Counter[tuple[str, str, str]] = Counter()
        self.tokens = 0
        self.examples: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        # `(label, change)` counts of `gold_anchor.anchor_record`, fed by the caller that anchored the record.
        self.gold_anchor: AnchorChanges = Counter()

    def _example(self, key: tuple[str, str, str], example: dict) -> None:
        bucket = self.examples[key]
        if self._max_examples is None or len(bucket) < self._max_examples:
            bucket.append(example)

    def add(self, view: RecordView) -> None:
        record = view.record
        gold = view.gold_spans
        raw_spans = list(record.get("spans") or ())
        sample_id = str(
            record.get("sample_id") or record.get("user_id") or self.records
        )
        self.records += 1
        self.gold_spans += len(gold)
        if gold:
            self.records_with_gold += 1
        groups = record_groups(record, self._benchmark)
        aligned = view.aligned_masks is not None
        self.track_records[ALIGNED_TRACK if aligned else VALUE_TRACK] += 1
        geometry = record_geometry(view, gold)

        # Value track first: it is the primary track when the masks do not align.
        index = ScrubbedIndex(view.view)
        verdicts: dict[tuple[str, str], ValueVerdict] = {}
        for label, _, _, value in gold:
            key = (label, value)
            verdict = verdicts.get(key)
            if verdict is None:
                verdict = verdicts[key] = value_verdict(self._matcher, view.scrubbed, view.view, index, label, value)
            self.span_outcomes[(VALUE_TRACK, label, verdict.outcome)] += 1
            if verdict.outcome == MISSED:
                self.untouched_spans[(VALUE_TRACK, label)] += 1

        # The word diff runs before the value-track pass, which reads the changed words as the record's detections,
        # and before the ledger step: a ledger occurrence spills only through words the rewrite changed. A masker
        # record whose masks failed to align is diffed too, for its token and character coverage only: its changed
        # words are no detections to judge (`word_confusion` would otherwise hijack the file's precision route).
        changed: set[TokenSpan] = set()
        if aligned:
            self._add_aligned(view, gold, raw_spans, groups, sample_id, geometry)
        else:
            changed = self._add_diff(view, geometry, judge=self._diff)
            self._add_value_track(view, gold, raw_spans, groups, sample_id, geometry, verdicts, changed)

        status = record.get(STATUS_COLUMN)
        if status is not None:
            self._add_anonymizer(record, str(status), gold)
        ledger = ledger_of(record)
        if ledger is not None:
            self._add_ledger(view, gold, ledger, geometry, changed)
        if self._radar is not None:
            # The regenerated-values analysis asks whether the value itself survived, not whether its units did.
            missed = {key for key, verdict in verdicts.items() if verdict.leaked}
            self._radar.add(
                view, sample_id, missed, None if status is None else str(status)
            )

    def _count_primary(
        self,
        sample_id: str,
        label: str,
        value: str,
        outcome: str,
        groups: Sequence[tuple[str, str]],
        raw_spans: Sequence[Mapping[str, object]],
        index: int,
        *,
        chars: CharCoverage,
    ) -> None:
        """Count one gold span on the primary track: its outcome, the breakdown axes and its token characters.

        A `missed` span is the untouched one of the relaxed reading (see `UNTOUCHED`); `chars` carries the gold,
        covered and whole-covered token characters behind the character level (see `CHAR_GOLD_KEY`).
        """
        self.span_outcomes[(PRIMARY_TRACK, label, outcome)] += 1
        if outcome == MISSED:
            self.untouched_spans[(PRIMARY_TRACK, label)] += 1
        self.char_gold[label] += chars.gold
        self.char_full[label] += chars.full
        self.char_removed[label] += chars.covered
        if self._span_sink is not None:
            self._span_sink(sample_id, label, value, outcome)
        span_axes = span_groups(raw_spans[index]) if 0 <= index < len(raw_spans) else []
        for field, group_value in (*groups, *span_axes):
            self.group_outcomes[(field, group_value, label, outcome)] += 1

    def _value_context(self, view: RecordView, value: str) -> str:
        match = self._matcher.pattern(value).search(view.view)
        if match is None:
            return context_window(view.scrubbed, 0, 0)
        return context_window(view.scrubbed, *match.span())

    def _add_aligned(
        self,
        view: RecordView,
        gold: Sequence[GoldSpan],
        raw_spans: Sequence[Mapping[str, object]],
        groups: Sequence[tuple[str, str]],
        sample_id: str,
        geometry: RecordGeometry,
    ) -> None:
        """The primary-track, token and character reading of a record whose masks align onto its text.

        Each gold span is judged on its identifying units under the masks (`units.covered_verdict`): `full` when every
        unit is covered whole, `missed` when none is touched, `partial` in between -- the rule the value track applies
        to a rewrite, so `[EMAIL]@gmail.com` and `willard@gmail.com` read alike.
        """
        masks = view.aligned_masks or []
        self.n_masks += len(masks)
        exact = {(start, end) for _, start, end in masks}
        outcomes: list[str] = []
        for index, (label, start, end, value) in enumerate(gold):
            verdict = covered_verdict(
                identifying_units(label, value), view.text, start, end, mask_flags(masks, start, end)
            )
            outcome = verdict.outcome
            outcomes.append(outcome)
            self.span_outcomes[(ALIGNED_TRACK, label, outcome)] += 1
            if outcome == MISSED:
                self.untouched_spans[(ALIGNED_TRACK, label)] += 1
            self._count_primary(
                sample_id,
                label,
                value,
                outcome,
                groups,
                raw_spans,
                index,
                chars=char_coverage(geometry, masks, start, end),
            )
            if (start, end) in exact:
                self.exact_boundary[label] += 1
            dominant = (
                dominant_mask_label(masks, start, end) if outcome != MISSED else None
            )
            if dominant is not None:
                self.gold_confusion[(label, dominant)] += 1
            if outcome != FULL:
                self._example(
                    (ALIGNED_TRACK, label, outcome),
                    {
                        "sample_id": sample_id,
                        "label": label,
                        "value": value,
                        "outcome": outcome,
                        "mask_label": dominant,
                        "units": list(verdict.survivors),
                        "context": context_window(view.text, start, end),
                    },
                )
        for mask_label, start, end in masks:
            gold_label = gold_label_under(geometry.typed_gold, geometry.ignored, start, end)
            self.mask_confusion[(mask_label, gold_label)] += 1
            if gold_label not in UNTYPED_GOLD and spills_over(geometry, start, end):
                self.mask_spill[(mask_label, gold_label)] += 1
                self._example(
                    (ALIGNED_TRACK, gold_label, SPILL),
                    {
                        "sample_id": sample_id,
                        "label": gold_label,
                        "value": view.text[start:end],
                        "outcome": SPILL,
                        "mask_label": mask_label,
                        "context": context_window(view.text, start, end),
                    },
                )
            self._add_detection_chars(self.mask_chars, geometry, mask_label, start, end)
        self._add_tokens(
            geometry,
            gold,
            lambda start, end: (dominant_mask_label(masks, start, end), mask_coverage(masks, start, end)),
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
        it covers, `(None, 0.0)` when the token survives. Every token with coverage enters `token_confusion` under
        the gold label beneath it (unless `detections` is off: a record whose detections cannot be located); every
        PII token enters `token_outcomes` under its span's verdict (`verdicts`, one per gold span) and its own
        coverage state. A token under two gold spans is counted once per span.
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
        raw_spans: Sequence[Mapping[str, object]],
        groups: Sequence[tuple[str, str]],
        sample_id: str,
        geometry: RecordGeometry,
        verdicts: Mapping[tuple[str, str], ValueVerdict],
        changed: set[TokenSpan],
    ) -> None:
        """The primary-track, token and character reading of a record whose output does not align onto its text.

        The span verdicts are the value verdicts (`value_verdict`). A rewrite cannot be aligned, so on the token and
        character levels its detections are the source words the diff `changed`, read like masks: a token is covered
        when its word was replaced or deleted, a character when it belongs to such a word. Nothing is inferred from
        the span verdict -- a surrogate that keeps the `com` of the e-mail leaves that token uncovered although the
        span is `full`. The changed words also feed the character precision (`word_chars`, see `MASK_CHARS_KEY`). A
        masker record that fell here because its masks failed to align has no detections to judge (its changed
        words were located but not counted), so it enters the recall side only.
        """
        detections = [(WORD_LABEL, start, end) for start, end in merge_intervals(changed)]
        for index, (label, start, end, value) in enumerate(gold):
            verdict = verdicts[(label, value)]
            self._count_primary(
                sample_id,
                label,
                value,
                verdict.outcome,
                groups,
                raw_spans,
                index,
                chars=char_coverage(geometry, detections, start, end),
            )
            if verdict.outcome != FULL:
                self._example(
                    (VALUE_TRACK, label, verdict.outcome),
                    {
                        "sample_id": sample_id,
                        "label": label,
                        "value": value,
                        "outcome": verdict.outcome,
                        "mask_label": None,
                        "units": list(verdict.survivors),
                        "context": self._value_context(view, value),
                    },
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
        gold: Sequence[GoldSpan],
        ledger: Sequence[tuple[str, str, str | None]],
        geometry: RecordGeometry,
        changed: set[TokenSpan],
    ) -> None:
        """Judge every applied replacement pair like a mask: one confusion count per occurrence of its original.

        Originals are deduplicated per record (first pair wins, as the scrubbers' single replacement pass does).
        A pair whose original still survives in the scrubbed text is `unapplied`, one whose original never occurs
        in the source text is `unlocated`; neither enters the precision. An occurrence over gold spills
        (`LEDGER_SPILL_KEY`) when it covers a clean word token that the rewrite `changed` (see `_add_diff`).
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
                    token in changed
                    for token in tokens_overlapping(geometry.clean, geometry.clean_starts, start, end)
                ):
                    self.ledger_spill[(pair_label, gold_label)] += 1

    def _add_diff(self, view: RecordView, geometry: RecordGeometry, *, judge: bool = True) -> set[TokenSpan]:
        """Judge every source word the rewrite changed like a mask token (see `WORD_LABEL`); returns their spans.

        With `judge` off (a masker record whose masks failed to align) the changed words are located but enter no
        counter: the record has no detections the precision could be read on.

        The inserted side of a `replace` opcode is the surrogate of the source words it replaces and is not a
        detection of its own; a pure `insert` is judged by the point it lands on and has no source characters, so
        it enters `word_confusion` only. Words are compared case-insensitively, so a re-cased word (`Mary` ->
        `MARY`) is no change: nothing identifying went away and nothing was detected. The token and character reading
        of the changed words is `_add_value_track`'s, which takes the returned spans.
        """
        source_words = list(WORD_RE.finditer(view.text))
        scrubbed_words = [match.group().casefold() for match in WORD_RE.finditer(view.scrubbed)]
        opcodes = difflib.SequenceMatcher(
            None,
            [match.group().casefold() for match in source_words],
            scrubbed_words,
            autojunk=False,
        ).get_opcodes()
        changed: set[TokenSpan] = set()
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                continue
            for word in source_words[i1:i2]:
                start, end = word.span()
                changed.add((start, end))
                if judge:
                    self.word_confusion[
                        (WORD_LABEL, gold_label_under(geometry.typed_gold, geometry.ignored, start, end))
                    ] += 1
            if not judge:
                continue
            if tag == "insert":
                position = source_words[i1 - 1].end() if i1 else 0
                if touches_span(geometry.typed_gold, position) or touches_span(geometry.ignored, position):
                    self.diff_skipped[INSERTED_AT_GOLD] += j2 - j1
                else:
                    self.word_confusion[(WORD_LABEL, NO_GT_TYPE)] += j2 - j1
        return changed

    def _add_anonymizer(
        self, record: Mapping[str, object], status: str, gold: Sequence[GoldSpan]
    ) -> None:
        self.anonymizer_records += 1
        self.status_counts[status] += 1
        pairs = parse_replacements(record.get(REPLACEMENTS_COLUMN))
        self.pairs_total += len(pairs)
        identity = [
            original for original, replacement in pairs if original == replacement
        ]
        self.identity_pairs += len(identity)
        self.unmatched_total += int(record.get(UNMATCHED_COLUMN) or 0)
        originals = [
            original for original, replacement in pairs if original != replacement
        ]
        outcome_by_value: dict[tuple[str, str], str] = {}
        for label, _, _, value in gold:
            key = (label, value)
            outcome = outcome_by_value.get(key)
            if outcome is None:
                outcome = outcome_by_value[key] = replacement_outcome(
                    self._matcher, value, originals, identity
                )
            self.replacement_outcomes[(label, outcome)] += 1

    def result(self) -> dict:
        anonymizer = None
        if self.anonymizer_records:
            anonymizer = {
                "records": self.anonymizer_records,
                "status_counts": dict(self.status_counts),
                "pairs_total": self.pairs_total,
                "identity_pairs": self.identity_pairs,
                "unmatched_total": self.unmatched_total,
                "replacement_outcomes": {
                    join_key(*key): count
                    for key, count in self.replacement_outcomes.items()
                },
            }
        return {
            "records": self.records,
            "records_with_gold": self.records_with_gold,
            "gold_spans": self.gold_spans,
            "n_masks": self.n_masks,
            "track_records": dict(self.track_records),
            "span_outcomes": {
                join_key(*key): count for key, count in self.span_outcomes.items()
            },
            UNTOUCHED_KEY: {
                join_key(*key): count for key, count in self.untouched_spans.items()
            },
            CHAR_GOLD_KEY: dict(self.char_gold),
            CHAR_FULL_KEY: dict(self.char_full),
            CHAR_REMOVED_KEY: dict(self.char_removed),
            "exact_boundary": dict(self.exact_boundary),
            "gold_confusion": {
                join_key(*key): count for key, count in self.gold_confusion.items()
            },
            "mask_confusion": {
                join_key(*key): count for key, count in self.mask_confusion.items()
            },
            "ledger_confusion": {
                join_key(*key): count for key, count in self.ledger_confusion.items()
            },
            "ledger_skipped": dict(self.ledger_skipped),
            "word_confusion": {
                join_key(*key): count for key, count in self.word_confusion.items()
            },
            "diff_skipped": dict(self.diff_skipped),
            MASK_SPILL_KEY: {join_key(*key): count for key, count in self.mask_spill.items()},
            LEDGER_SPILL_KEY: {join_key(*key): count for key, count in self.ledger_spill.items()},
            MASK_CHARS_KEY: {join_key(*key): count for key, count in self.mask_chars.items()},
            WORD_CHARS_KEY: {join_key(*key): count for key, count in self.word_chars.items()},
            TOKEN_CONFUSION_KEY: {join_key(*key): count for key, count in self.token_confusion.items()},
            TOKEN_OUTCOMES_KEY: {join_key(*key): count for key, count in self.token_outcomes.items()},
            TOKENS_KEY: self.tokens,
            "gold_anchor": {
                join_key(*key): count for key, count in self.gold_anchor.items()
            },
            "group_outcomes": {
                join_key(*key): count for key, count in self.group_outcomes.items()
            },
            "anonymizer": anonymizer,
            "radar": self._radar.result() if self._radar is not None else None,
            "examples": {
                join_key(*key): examples for key, examples in self.examples.items()
            },
        }


def evaluate_benchmark_file(
    path: Path, *, max_examples: int | None = MAX_EXAMPLES
) -> dict:
    """Record-type and span-level statistics of one scrubbed benchmark file, from a single pass."""
    path = Path(path)
    benchmark = path.parent.name
    classified = classify_benchmark_dir(benchmark)
    if classified is None:
        raise ValueError(
            f"{path} is not under a benchmark directory (known: {EVAL_BENCHMARK_NAMES})"
        )
    dataset, data_type = classified
    _, scrubber = split_scrubbed_stem(path)
    record_accumulator = ScrubbedFileAccumulator(path, max_examples=max_examples)
    span_accumulator = SpanAccumulator(
        benchmark, scrubber=scrubber, max_examples=max_examples
    )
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
    return sorted(
        path
        for name in benchmarks
        for path in (scrubbed_dir / name).glob(SCRUBBED_GLOB)
    )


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


def count_lines(path: Path, *, memo: bool = True) -> int:
    """Newline count, memoised on the file's `(size, mtime_ns)` so rewrites still force a recount."""
    stat = path.stat()
    stamp = [stat.st_size, stat.st_mtime_ns]
    key = str(path.resolve())
    counts = _load_line_counts() if memo else {}
    cached = counts.get(key)
    if cached is not None and list(cached[:2]) == stamp:
        return int(cached[2])
    lines = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(LINE_COUNT_CHUNK):
            lines += chunk.count(b"\n")
    if memo:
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


def _cache_header(cache_path: Path) -> dict[str, object] | None:
    """The cache payload without `result`, parsed from the head of the file; None when the layout is not ours."""
    with open(cache_path, "rb") as handle:
        head = handle.read(CACHE_HEADER_BYTES).decode("utf-8", errors="ignore")
    cut = head.find(f', "{CACHE_RESULT_KEY}": ')
    return json.loads(head[:cut] + "}") if cut >= 0 else None


def is_cached(scrubbed_path: Path, *, cache_dir: Path = BENCHMARK_EVAL_DIR) -> bool:
    """Whether a current cached result exists for a scrubbed file, judged from the cache header alone.

    The result part of a cache file runs to tens of MB for the large benchmarks, so a status check must not parse it.
    """
    cache_path = cache_path_for(scrubbed_path, cache_dir)
    if not cache_path.exists():
        return False
    header = _cache_header(cache_path)
    return (
        header is not None
        and header.get("eval_version") == EVAL_VERSION
        and header.get("data_universe") == DATA_UNIVERSE
        and header.get("source") == source_stamp(scrubbed_path)
    )


def load_cached(
    scrubbed_path: Path, *, cache_dir: Path = BENCHMARK_EVAL_DIR
) -> dict | None:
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
    partial = cache_path.with_name(cache_path.name + PARTIAL_SUFFIX)
    serialized = json.dumps(payload, ensure_ascii=False)
    partial.write_text(serialized, encoding="utf-8")
    os.replace(partial, cache_path)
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
    megabytes for a Nemotron rewriter) is parsed in the worker, pickled, and unpickled here again, and the pool
    forks a kernel that already holds the previous results. Reading the hits in the calling process halves the
    notebook's load cell.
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
        job = partial(
            evaluate_or_load,
            cache_dir=cache_dir,
            force=force,
            max_examples=max_examples,
        )
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(stale)))) as pool:
            loaded.update(zip(stale, pool.map(job, [paths[index] for index in stale])))
    return [loaded[index] for index in range(len(paths))]


# --- Summaries over one span_eval dict -----------------------------------------------------------------


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def outcome_counts(span_eval: Mapping[str, object], track: str) -> dict[str, Counter]:
    """Per gold label `Counter(full, partial, missed)` on one track."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for key, count in span_eval["span_outcomes"].items():  # type: ignore[union-attr]
        key_track, label, outcome = split_key(key)
        if key_track == track:
            counts[label][outcome] += count
    return dict(counts)


def untouched_counts(span_eval: Mapping[str, object], track: str) -> Counter[str]:
    """Per gold label count of spans no identifying unit of which was removed on one track (`UNTOUCHED`).

    Since EVAL_VERSION 17 these are exactly the `missed` spans, which also stand in for a result written before
    EVAL_VERSION 10 (or by a copy-threshold sweep cached before it) that has no `untouched_spans`.
    """
    counts: Counter[str] = Counter()
    untouched = span_eval.get(UNTOUCHED_KEY)
    if untouched is None:
        for label, outcomes in outcome_counts(span_eval, track).items():
            counts[label] = outcomes.get(MISSED, 0)
        return counts
    for key, count in untouched.items():  # type: ignore[union-attr]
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


def recall_by_label(
    span_eval: Mapping[str, object], track: str
) -> dict[str, dict[str, float]]:
    """`n`, outcome / touched counts and strict / lenient / relaxed recall per gold label on one track.

    Strict counts `full` spans, lenient adds `partial`, relaxed counts every span with at least one changed character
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
    (`char_removed`); see `CHAR_GOLD_KEY`. NaN on a cache without character data, and in the strict reading on one
    older than EVAL_VERSION 16.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    gold = span_eval.get(CHAR_GOLD_KEY)
    hits = span_eval.get(CHAR_FULL_KEY if mode == STRICT else CHAR_REMOVED_KEY)
    if gold is None or hits is None:
        return math.nan
    return _ratio(sum(hits.values()), sum(gold.values()))  # type: ignore[union-attr]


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


def _spill_total(spill: Mapping[str, int]) -> int:
    """Spilling hits of a spill counter: the keys over a real gold label (`kind_scope` remaps dropped kinds to IGNORED)."""
    return sum(count for key, count in spill.items() if split_key(key)[1] not in UNTYPED_GOLD)


def detection_spill(span_eval: Mapping[str, object], source: str | None) -> Mapping[str, int]:
    """The spill counter of the detections `detection_confusion` picked; empty on the diff route and on an older cache."""
    key = SPILL_KEY_BY_SOURCE.get(source) if source is not None else None
    return (span_eval.get(key) or {}) if key else {}  # type: ignore[return-value]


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
    (`detection_spill`) from the true to the false positives and reads the strict recall, relaxed counts every hit
    and reads the relaxed recall. Both readings are always reported under their own names (`precision_strict`, ...).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    confusion, source, track = detection_confusion(span_eval)
    hits, fp, ignored = _confusion_totals(confusion)
    spills = _spill_total(detection_spill(span_eval, source))
    precisions = {STRICT: _ratio(hits - spills, hits + fp), RELAXED: _ratio(hits, hits + fp)}
    recalls = track_recall(span_eval, track)
    recall_by_mode = {name: recalls[RECALL_BY_MODE[name]] for name in MODES}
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


def _precision_by_label(
    confusion: Mapping[str, int], spill: Mapping[str, int] | None = None, *, mode: str = STRICT
) -> dict[str, dict[str, float]]:
    """Per detection label `tp` / `fp` / `spills` / `precision`; in strict mode the spilling hits are false positives."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    counts: dict[str, Counter] = defaultdict(Counter)
    for key, count in confusion.items():
        detection_label, gold_label = split_key(key)
        if gold_label == IGNORED_GT_TYPE:
            continue
        counts[detection_label]["fp" if gold_label == NO_GT_TYPE else "tp"] += count
    for key, count in (spill or {}).items():
        detection_label, gold_label = split_key(key)
        if gold_label not in UNTYPED_GOLD:
            counts[detection_label]["spills"] += count
    by_label: dict[str, dict[str, float]] = {}
    for label, c in counts.items():
        moved = c["spills"] if mode == STRICT else 0
        tp, fp = c["tp"] - moved, c["fp"] + moved
        by_label[label] = {"tp": tp, "fp": fp, "spills": c["spills"], "precision": _ratio(tp, tp + fp)}
    return by_label


def precision_by_mask_label(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, dict[str, float]]:
    """Precision per mask label; in strict mode a spilling mask is a false positive (see `MASK_SPILL_KEY`)."""
    return _precision_by_label(span_eval["mask_confusion"], span_eval.get(MASK_SPILL_KEY), mode=mode)  # type: ignore[arg-type]


def precision_by_pair_label(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, dict[str, float]]:
    """Precision of the applied replacement pairs per claimed type (`REPLACEMENT` for untyped ledgers)."""
    return _precision_by_label(
        span_eval.get("ledger_confusion") or {},  # type: ignore[arg-type]
        span_eval.get(LEDGER_SPILL_KEY),  # type: ignore[arg-type]
        mode=mode,
    )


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


def token_counts(span_eval: Mapping[str, object]) -> dict[str, int] | None:
    """The token-level totals of one file (see `TOKEN_CONFUSION_KEY`), None for a cache older than EVAL_VERSION 14.

    `pii_tokens` are the tokens under gold spans, `token_strict` the fully covered ones (`masked`), `token_relaxed`
    the ones with any coverage; `tp` / `fp` / `ignored` are the tokens with coverage by the gold label under them (`tp`
    differs from `token_relaxed` through tokens under two gold spans, counted once per span, and through the tokens
    of a masker record whose masks failed to align, which has no detections to judge).
    """
    outcomes = span_eval.get(TOKEN_OUTCOMES_KEY)
    if outcomes is None:
        return None
    pii = strict_hits = relaxed_hits = 0
    for key, count in outcomes.items():  # type: ignore[union-attr]
        _, _, state = split_key(key)
        pii += count
        if state == TOKEN_MASKED:
            strict_hits += count
        if state != TOKEN_UNMASKED:
            relaxed_hits += count
    tp, fp, ignored = _confusion_totals(span_eval.get(TOKEN_CONFUSION_KEY) or {})  # type: ignore[arg-type]
    return {
        TOKENS_KEY: int(span_eval.get(TOKENS_KEY) or 0),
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
    return TOKENS_FROM_DIFF if span_eval.get("word_confusion") else TOKENS_FROM_MASKS


def token_prf(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, float | str | None]:
    """Token-level precision, recall and F1 of one file (see `TOKEN_CONFUSION_KEY`).

    Precision = masked PII tokens / masked tokens, the same in both modes. `mode` (`MODES`) picks the recall behind
    `recall` / `f1` / `fn`: strict = fully covered PII tokens / PII tokens, relaxed = PII tokens with any coverage /
    PII tokens; both are always reported (`token_strict`, `token_relaxed`). Every number is NaN on a cache without
    token data.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    counts = token_counts(span_eval)
    if counts is None:
        return {
            "tokens": 0,
            "pii_tokens": 0,
            "tp": math.nan,
            "fp": math.nan,
            "fn": math.nan,
            "ignored": math.nan,
            "precision": math.nan,
            "recall": math.nan,
            "mode": mode,
            TOKEN_STRICT: math.nan,
            TOKEN_RELAXED: math.nan,
            "f1": math.nan,
            "source": None,
        }
    precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
    recalls = {name: _ratio(counts[name], counts["pii_tokens"]) for name in (TOKEN_STRICT, TOKEN_RELAXED)}
    chosen = recalls[TOKEN_BY_MODE[mode]]
    return {
        "tokens": counts[TOKENS_KEY],
        "pii_tokens": counts["pii_tokens"],
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["pii_tokens"] - counts[TOKEN_BY_MODE[mode]],
        "ignored": counts["ignored"],
        "precision": precision,
        "recall": chosen,
        "mode": mode,
        **recalls,
        "f1": _f1(precision, chosen),
        "source": token_source(span_eval),
    }


def token_recall_by_label(span_eval: Mapping[str, object]) -> dict[str, dict[str, float]]:
    """Per gold label: PII tokens (`n`), strict / relaxed hit counts and the two token recalls."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for key, count in (span_eval.get(TOKEN_OUTCOMES_KEY) or {}).items():  # type: ignore[union-attr]
        label, _, state = split_key(key)
        counts[label]["n"] += count
        if state == TOKEN_MASKED:
            counts[label][TOKEN_STRICT] += count
        if state != TOKEN_UNMASKED:
            counts[label][TOKEN_RELAXED] += count
    return {
        label: {
            "n": c["n"],
            TOKEN_STRICT: c[TOKEN_STRICT],
            TOKEN_RELAXED: c[TOKEN_RELAXED],
            f"{TOKEN_STRICT}_recall": _ratio(c[TOKEN_STRICT], c["n"]),
            f"{TOKEN_RELAXED}_recall": _ratio(c[TOKEN_RELAXED], c["n"]),
        }
        for label, c in counts.items()
    }


def char_source(span_eval: Mapping[str, object]) -> str | None:
    """Whose characters the character precision counts: the words a rewriter changed, else the masks; None without data."""
    if span_eval.get(WORD_CHARS_KEY):
        return TOKENS_FROM_DIFF
    if span_eval.get(MASK_CHARS_KEY) is not None:
        return TOKENS_FROM_MASKS
    return None


def char_prf(span_eval: Mapping[str, object], *, mode: str = STRICT) -> dict[str, float | str | None]:
    """Character-level precision, recall and F1 of one file (see `MASK_CHARS_KEY`).

    Precision = covered token characters on gold / covered token characters outside ignore spans, the covered
    characters being under the masks for a masker and in the changed words for a rewriter (`source`); the same in
    both modes. `mode` (`MODES`) picks the recall behind `recall` / `f1`: strict = characters of the token pieces
    covered whole, relaxed = every covered gold token character, over the gold token characters (`gold_chars`); both
    are always reported (`char_strict`, `char_relaxed`). Every number is NaN on a cache without character data.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    source = char_source(span_eval)
    recalls = {CHAR_BY_MODE[name]: char_recall(span_eval, mode=name) for name in MODES}
    chosen = recalls[CHAR_BY_MODE[mode]]
    gold_chars = sum((span_eval.get(CHAR_GOLD_KEY) or {}).values())  # type: ignore[union-attr]
    if source is None:
        return {
            "gold_chars": gold_chars,
            "tp": math.nan,
            "fp": math.nan,
            "ignored": math.nan,
            "precision": math.nan,
            "recall": chosen,
            "mode": mode,
            **recalls,
            "f1": math.nan,
            "source": None,
        }
    chars = span_eval.get(WORD_CHARS_KEY if source == TOKENS_FROM_DIFF else MASK_CHARS_KEY) or {}
    tp, fp, ignored = _confusion_totals(chars)  # type: ignore[arg-type]
    precision = _ratio(tp, tp + fp)
    return {
        "gold_chars": gold_chars,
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


def char_recall_by_label(span_eval: Mapping[str, object]) -> dict[str, dict[str, float]]:
    """Per gold label: gold characters (`n`), strict / relaxed removed characters and the two character recalls.

    Empty on a cache without character data; the strict side is NaN on one older than EVAL_VERSION 16.
    """
    gold = span_eval.get(CHAR_GOLD_KEY)
    if gold is None:
        return {}
    full = span_eval.get(CHAR_FULL_KEY)
    removed = span_eval.get(CHAR_REMOVED_KEY) or {}
    return {
        label: {
            "n": n,
            CHAR_STRICT: math.nan if full is None else full.get(label, 0),  # type: ignore[union-attr]
            CHAR_RELAXED: removed.get(label, 0),  # type: ignore[union-attr]
            f"{CHAR_STRICT}_recall": math.nan if full is None else _ratio(full.get(label, 0), n),  # type: ignore[union-attr]
            f"{CHAR_RELAXED}_recall": _ratio(removed.get(label, 0), n),  # type: ignore[union-attr]
        }
        for label, n in gold.items()  # type: ignore[union-attr]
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
    if callable(threshold):
        threshold_of: LabelThreshold = threshold
    else:
        threshold_of = lambda _label: threshold
    judged = regenerated = changed_or_not = 0
    for key, count in radar["distances"].items():  # type: ignore[union-attr]
        label, distance = split_key(key)
        cutoff = threshold_of(label)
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
    (`MODES`) is the reading behind `recall` / `precision` / `f1` / `token_recall` / `token_f1`; both readings are
    reported alongside (`recall_strict` / `recall_relaxed`, `precision_strict` / `precision_relaxed`, `f1_strict` /
    `f1_relaxed`, `token_strict` / `token_relaxed`, `char_strict` / `char_relaxed`); `char_recall` / `char_f1` follow
    `mode` too, while `char_precision` (`char_prf`) is the same in both.
    """
    rows = []
    for result in results:
        span_eval = result["span_eval"]
        record_eval = result["record_eval"]
        prf = detection_prf(span_eval, mode=mode)
        tokens = token_prf(span_eval, mode=mode)
        chars = char_prf(span_eval, mode=mode)
        types = mask_type_accuracy(span_eval)
        threshold = (
            partial(radar_threshold, str(result["benchmark"]))
            if callable(radar_threshold)
            else radar_threshold
        )
        radar = (
            radar_summary(span_eval["radar"], threshold=threshold)
            if span_eval.get("radar")
            else None
        )
        keys = _keys(result)
        rows.append(
            {
                **keys,
                "records": span_eval["records"],
                "gold_spans": span_eval["gold_spans"],
                "n_masks": span_eval["n_masks"],
                "aligned_share": _ratio(
                    span_eval["track_records"].get(ALIGNED_TRACK, 0),
                    span_eval["records"],
                ),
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
                # The token-level reading of the same file (`token_prf`) in the same mode: precision over masked
                # tokens, counts in tokens.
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
                # The character-level reading (`char_prf`) in the same mode: recall and F1 follow it, precision does not.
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
                "mean_len_ratio": record_eval["mean_len_ratio"],
                "file": result["file"],
            }
        )
    return pd.DataFrame(rows)


# The columns of `file_frame` computed from the detections rather than from the gold spans.
PRECISION_COLUMNS = (
    "precision",
    PRECISION_STRICT,
    PRECISION_RELAXED,
    "precision_source",
    "f1",
    F1_STRICT,
    F1_RELAXED,
    "tp",
    "fp",
    "spills",
    "token_precision",
    "token_f1",
    "token_tp",
    "token_fp",
    "token_source",
    "char_precision",
    "char_f1",
    "char_tp",
    "char_fp",
    "char_source",
)


def blank_precision(
    frame: pd.DataFrame, benchmarks: Iterable[str] = SINGLE_PERSON_BENCHMARKS
) -> pd.DataFrame:
    """Copy of a `file_frame` with `PRECISION_COLUMNS` blanked on the given benchmarks.

    The single-person benchmarks annotate one person per document, so a detection over anybody else's real name,
    phone or e-mail is counted as a false positive; their precision is a property of the gold's scope rather than of
    the scrubber. Recall, which only ever looks at annotated spans, is left as it is.
    """
    hidden = frame.benchmark.isin(frozenset(benchmarks))
    return frame.assign(
        **{
            column: (
                frame[column].astype(float)
                if is_numeric_dtype(frame[column])
                else frame[column]
            ).where(~hidden)
            for column in PRECISION_COLUMNS
        }
    )


def split_by_gold_scope(
    frame: pd.DataFrame, benchmarks: Iterable[str] = SINGLE_PERSON_BENCHMARKS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`(every_person, single_person)` halves of a file frame, split on what the gold set out to annotate.

    Precision and F1 only mean something on the half whose gold marks every person in the document; on the other
    half `blank_precision` empties them, so the two belong in separate tables rather than one table with holes in
    it. Both halves keep every column: it is the caller that picks which metrics to show.
    """
    single = frame.benchmark.isin(frozenset(benchmarks))
    return frame.loc[~single], frame.loc[single]


def span_outcome_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Long table: one row per (file, track, label, outcome)."""
    rows = [
        {
            **_keys(result),
            "track": track,
            "label": label,
            "outcome": outcome,
            "count": count,
        }
        for result in results
        for key, count in result["span_eval"]["span_outcomes"].items()
        for track, label, outcome in [split_key(key)]
    ]
    return pd.DataFrame(rows)


def label_recall_frame(
    results: Iterable[Mapping[str, object]], track: str = PRIMARY_TRACK
) -> pd.DataFrame:
    rows = [
        {**_keys(result), "label": label, **stats}
        for result in results
        for label, stats in recall_by_label(result["span_eval"], track).items()
    ]
    return pd.DataFrame(rows)


def token_label_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Long table: one row per (file, label) with the token-level counts and recalls (`token_recall_by_label`)."""
    rows = [
        {**_keys(result), "label": label, **counts}
        for result in results
        for label, counts in token_recall_by_label(result["span_eval"]).items()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            *KEY_COLUMNS,
            "label",
            "n",
            TOKEN_STRICT,
            TOKEN_RELAXED,
            f"{TOKEN_STRICT}_recall",
            f"{TOKEN_RELAXED}_recall",
        ],
    )


def char_label_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Long table: one row per (file, label) with the character-level counts and recalls (`char_recall_by_label`)."""
    rows = [
        {**_keys(result), "label": label, **counts}
        for result in results
        for label, counts in char_recall_by_label(result["span_eval"]).items()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            *KEY_COLUMNS,
            "label",
            "n",
            CHAR_STRICT,
            CHAR_RELAXED,
            f"{CHAR_STRICT}_recall",
            f"{CHAR_RELAXED}_recall",
        ],
    )


def gold_anchor_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """One row per (benchmark, label): gold spans `n`, how many `moved` onto their value, how many were `unextracted`.

    `retired` counts the spans `gold_anchor` sent to `ignore_spans` as partial disclosures and `non_pii` those it
    sent there as no personal data (`gold_sensitivity`); both are outside `n`, which is the gold the scrubbers are
    scored on, and the two shares are taken over `n` plus both. `relabelled` counts the spans of `n` whose label the
    current taxonomy re-derived from `source_label` (`gold_label`), so the row's label is theirs after the change.

    The counts come from the gold alone and repeat across a benchmark's scrubbers, so one result per benchmark is
    read (the first seen).
    """
    seen: set[str] = set()
    rows = []
    for result in results:
        benchmark = str(result["benchmark"])
        if benchmark in seen:
            continue
        seen.add(benchmark)
        per_label: dict[str, Counter[str]] = defaultdict(Counter)
        for key, count in (result["span_eval"].get("gold_anchor") or {}).items():  # type: ignore[union-attr]
            label, change = split_key(key)
            per_label[label][change] += count
        for label, counts in per_label.items():
            n = counts[anchor.MOVED] + counts[anchor.UNCHANGED]
            annotated = n + counts[anchor.RETIRED] + counts[anchor.NON_PII]
            rows.append(
                {
                    "benchmark": benchmark,
                    "label": label,
                    "n": n,
                    "moved": counts[anchor.MOVED],
                    "unextracted": counts[anchor.UNEXTRACTED],
                    "retired": counts[anchor.RETIRED],
                    "non_pii": counts[anchor.NON_PII],
                    "relabelled": counts[anchor.RELABELLED],
                    "moved_share": _ratio(counts[anchor.MOVED], n),
                    "retired_share": _ratio(counts[anchor.RETIRED], annotated),
                    "non_pii_share": _ratio(counts[anchor.NON_PII], annotated),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "benchmark",
            "label",
            "n",
            "moved",
            "unextracted",
            "retired",
            "non_pii",
            "relabelled",
            "moved_share",
            "retired_share",
            "non_pii_share",
        ],
    )


def gold_confusion_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = [
        {
            **_keys(result),
            "gold_label": gold_label,
            "mask_label": mask_label,
            "count": count,
            "equivalent": is_equivalent(mask_label, gold_label),
            "typeable": gold_label in TYPEABLE_GOLD_LABELS,
        }
        for result in results
        for key, count in result["span_eval"]["gold_confusion"].items()
        for gold_label, mask_label in [split_key(key)]
    ]
    return pd.DataFrame(rows)


def mask_confusion_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = [
        {
            **_keys(result),
            "mask_label": mask_label,
            "gold_label": gold_label,
            "count": count,
        }
        for result in results
        for key, count in result["span_eval"]["mask_confusion"].items()
        for mask_label, gold_label in [split_key(key)]
    ]
    return pd.DataFrame(rows)


def ledger_confusion_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Applied replacement pairs of the rewrite scrubbers: (file, pair_label, gold_label, count)."""
    rows = [
        {
            **_keys(result),
            "pair_label": pair_label,
            "gold_label": gold_label,
            "count": count,
        }
        for result in results
        for key, count in (result["span_eval"].get("ledger_confusion") or {}).items()
        for pair_label, gold_label in [split_key(key)]
    ]
    return pd.DataFrame(
        rows,
        columns=[
            *FRAME_KEY_COLS,
            "base_scrubber",
            "threshold",
            "rewrite",
            "pair_label",
            "gold_label",
            "count",
        ],
    )


def group_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Long table of the breakdown axes: (file, field, value, label, outcome, count) on the primary track."""
    rows = [
        {
            **_keys(result),
            "field": field,
            "value": value,
            "label": label,
            "outcome": outcome,
            "count": count,
        }
        for result in results
        for key, count in result["span_eval"]["group_outcomes"].items()
        for field, value, label, outcome in [split_key(key)]
    ]
    return pd.DataFrame(rows)


def anonymizer_status_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = []
    for result in results:
        anonymizer = result["span_eval"].get("anonymizer")
        if not anonymizer:
            continue
        for status, count in anonymizer["status_counts"].items():
            rows.append(
                {
                    **_keys(result),
                    "status": status,
                    "count": count,
                    "share": count / anonymizer["records"],
                }
            )
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, "status", "count", "share"])


def anonymizer_pairs_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = []
    for result in results:
        anonymizer = result["span_eval"].get("anonymizer")
        if not anonymizer:
            continue
        rows.append(
            {
                **_keys(result),
                "records": anonymizer["records"],
                "pairs_total": anonymizer["pairs_total"],
                "identity_pairs": anonymizer["identity_pairs"],
                "identity_share": _ratio(
                    anonymizer["identity_pairs"], anonymizer["pairs_total"]
                ),
                "pairs_per_record": _ratio(
                    anonymizer["pairs_total"], anonymizer["records"]
                ),
                "unmatched_per_record": _ratio(
                    anonymizer["unmatched_total"], anonymizer["records"]
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            *KEY_COLUMNS,
            "records",
            "pairs_total",
            "identity_pairs",
            "identity_share",
            "pairs_per_record",
            "unmatched_per_record",
        ],
    )


def replacement_outcome_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = [
        {**_keys(result), "label": label, "outcome": outcome, "count": count}
        for result in results
        if result["span_eval"].get("anonymizer")
        for key, count in result["span_eval"]["anonymizer"][
            "replacement_outcomes"
        ].items()
        for label, outcome in [split_key(key)]
    ]
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, "label", "outcome", "count"])


def _radar_frame(
    results: Iterable[Mapping[str, object]], table: str, columns: Sequence[str]
) -> pd.DataFrame:
    """Long table of one `radar` counter: the file keys, the split key columns and `count`."""
    rows = [
        {**_keys(result), **dict(zip(columns, split_key(key))), "count": count}
        for result in results
        if result["span_eval"].get("radar")
        for key, count in result["span_eval"]["radar"][table].items()
    ]
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, *columns, "count"])


def radar_outcome_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    return _radar_frame(results, "outcomes", ("label", "outcome"))


def radar_distance_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Judged spans per (file, label, distance bin): the normalized Levenshtein distance value vs surrogate."""
    frame = _radar_frame(results, "distances", ("label", "distance"))
    frame["distance"] = frame.distance.astype(float)
    return frame


def radar_shape_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Regenerated spans only: shape verdict per gold label."""
    return _radar_frame(results, "shape_verdicts", ("label", "verdict"))


def radar_looks_like_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Regenerated spans only: the kind the surrogate is shaped like (the label itself when same_type)."""
    return _radar_frame(results, "looks_like", ("label", "looks_like"))


def radar_source_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    return _radar_frame(results, "sources", ("outcome", "source"))


def radar_agreement_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Non-kept spans: whether the ledger pair and the anchor capture agree on the surrogate."""
    return _radar_frame(results, "capture_agreement", ("agreement",))


def radar_ambiguous_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    return _radar_frame(results, "ambiguous_reasons", ("label", "anchor_status"))


def radar_status_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Anonymizer files only: outcome per `anonymizer_status`."""
    return _radar_frame(results, "status_outcomes", ("status", "outcome"))


def radar_claimed_type_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Ledger pairs that carry a type (openpipe_radar): the claimed type per gold label, judged like mask labels."""
    frame = _radar_frame(results, "claimed_types", ("label", "pii_type"))
    frame["equivalent"] = [
        is_equivalent(pii_type, label)
        for pii_type, label in zip(frame.pii_type, frame.label)
    ]
    frame["typeable"] = frame.label.isin(TYPEABLE_GOLD_LABELS)
    return frame


def radar_example_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = [
        {**_keys(result), **example}
        for result in results
        if result["span_eval"].get("radar")
        for examples in result["span_eval"]["radar"]["examples"].values()
        for example in examples
    ]
    return pd.DataFrame(rows)


def example_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    rows = [
        {**_keys(result), "track": track, **example}
        for result in results
        for key, examples in result["span_eval"]["examples"].items()
        for track, _, _ in [split_key(key)]
        for example in examples
    ]
    return pd.DataFrame(rows)
