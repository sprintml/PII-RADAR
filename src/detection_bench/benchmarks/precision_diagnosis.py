"""Where a gate-scored masker's precision goes: every false positive of the mask-coverage scorer, with its causes.

`mask_coverage.record_counts` scores span precision on runs of selected characters outside gold and token precision
on selected lexical tokens without gold, counts both and throws the units away. `score_document` repeats that scoring
over explicit gold and keeps every unit, so `commands.diagnose_masking_precision` can reconcile each document with the
selection caches and still say what the false positives are. `diagnose_record` attaches the facts that test the
usual suspects: how many words a run covers and whether it covers them whole, what stops it on either side (gold, an
out-of-scope annotation, copied text, the edge of the document) and across which separator, how far it sits from
gold, whether it lies inside the annotation as written before `gold_anchor` moved its borders, where it sits in its
line, whether the same string is annotated elsewhere in the document, and the gate's P(copy) over it.

Two counterfactual scorings ride along: the annotations' raw borders (before the prefix strip and the value
anchoring) and the selection widened to whole lexical tokens (the gate decides per model piece, one digit per piece,
so a word can break into several runs). Nothing here feeds a reported table, and the module is deliberately left out
of `selection.policy_info()`'s hash, so editing it never re-keys a mask-coverage cache.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

from .entity_replacement import lexical_tokens, substantive
from .generic_tokens import scored_generic_positions
from .gold_anchor import IGNORE_SPANS_KEY, anchor_record, anchor_span, annotates_partial_disclosure
from .gold_label import LABEL_KEY, relabel_record
from .gold_prefix import END_KEY, SPANS_KEY, START_KEY, VALUE_KEY, strip_record_prefixes
from .gold_sensitivity import annotates_non_pii

Span = tuple[int, int]

# Status of an annotation: scored gold, an annotation of a kind the system does not claim, a span `gold_anchor`
# retired (partial disclosure, not personal data), or a region the benchmark itself marks as ignored. Everything but
# GOLD is an ignored region of the scorer.
GOLD = "gold"
OUT_OF_SCOPE = "out_of_scope"
RETIRED = "retired"
SUPPLIED_IGNORE = "ignored"
IGNORED_STATUSES = frozenset({OUT_OF_SCOPE, RETIRED, SUPPLIED_IGNORE})

# What stops a false-positive run on one side: the nearest substantive character beyond it.
GOLD_SELECTED = "gold_selected"
GOLD_UNSELECTED = "gold_unselected"
IGNORED_SELECTED = "ignored_selected"
IGNORED_UNSELECTED = "ignored_unselected"
COPIED = "copied"
EDGE = "edge"
GOLD_BREAKS = frozenset({GOLD_SELECTED, GOLD_UNSELECTED})
IGNORED_BREAKS = frozenset({IGNORED_SELECTED, IGNORED_UNSELECTED})

# The characters between a run and that character.
SEP_NONE = "none"
SEP_INWORD = "inword_punct"
SEP_PUNCT = "punct"
SEP_SPACE = "space"
SEP_NEWLINE = "newline"
INWORD_PUNCT = frozenset("-'’_./@")

# Which characters a run selects, and their case.
DIGITS = "digits"
LETTERS = "letters"
ALNUM = "alnum"
UPPER = "upper"
TITLE = "title"
LOWER = "lower"
CASELESS = "caseless"
NO_LETTERS = "no_letters"

# Where a run sits in the word it covers part of.
WHOLE = "whole"
PREFIX = "prefix"
SUFFIX = "suffix"
MIDDLE = "middle"

# Bracket pairs a run can sit inside on its own line, tested in this order.
BRACKETS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {"angle": ("<", ">"), "square": ("[", "]"), "curly": ("{", "}"), "paren": ("(", ")")}
)
ANGLE = "angle"
COLONS = (":", "：")
# A key or label: the run is followed by an optional closing quote and a colon or equals sign (``"city":``,
# ``State:``, ``user=``), or it is the name of an angle-bracket tag (``<city>``, ``</Country>``).
FIELD_AFTER_RE = re.compile(r"[ \t]*[\"'”’]?[ \t]*[:=：]")
TAG_OPEN_RE = re.compile(r"</?\s*$")
# Gendered words a profile-conditioned rewriter edits to keep the surrogate consistent; none is a gold kind here.
GENDER_WORDS = frozenset(
    {"male", "males", "female", "females", "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "he",
     "she", "him", "her", "his", "hers", "himself", "herself", "mr", "mrs", "ms", "miss", "sir", "madam", "husband",
     "wife", "son", "daughter", "father", "mother", "brother", "sister", "gender", "sex", "masculine", "feminine",
     "nonbinary", "non-binary"}
)
# An age: a number followed by a year unit or preceded by an age cue.
AGE_AFTER_RE = re.compile(r"\s*-?\s*(?:years?|yrs?|y/?o)\b(?:\s*-?\s*old)?", re.IGNORECASE)
AGE_BEFORE_RE = re.compile(r"\b(?:aged?|age:)\s*$", re.IGNORECASE)
# Context window (characters on either side) of a rendered run, and the markers of the rendering.
CONTEXT_CHARS = 50
GOLD_OPEN, GOLD_CLOSE = "⟦", "⟧"
IGNORED_OPEN, IGNORED_CLOSE = "⟨", "⟩"
SELECTED_OPEN, SELECTED_CLOSE = "«", "»"
NEWLINE_MARK = "⏎"
# Lexical tokens of an annotation shorter than this are left out of the in-document repeat lookup (initials).
MIN_REPEAT_TOKEN_CHARS = 2
# P(copy) histogram: lower edges of the bins. The stored gate keeps tokens under 0.999 only, so a character no stored
# token covers reads 1.0 and falls in the last bin; the copy thresholds the notebooks use are all bin edges.
UNSTORED_P = 1.0
P_EDGES: tuple[float, ...] = (*(round(0.05 * i, 2) for i in range(20)), 0.999)
# Token distance to the nearest gold token: one bucket per distance up to this, then the ranges below.
EXACT_DISTANCES = 10
DISTANCE_RANGES: tuple[tuple[int, int], ...] = ((11, 20), (21, 50))
FAR = "51+"
NO_GOLD = "no_gold"


@dataclass(frozen=True)
class Annotation:
    """One annotation of a document after `gold_anchor`, with the borders it was written with."""

    start: int
    end: int
    raw_start: int
    raw_end: int
    label: str
    status: str


@dataclass(frozen=True)
class DocumentGold:
    """A document's annotations, split the way `mask_coverage.record_counts` splits them."""

    text: str
    language: object
    annotations: tuple[Annotation, ...]

    def gold(self, *, raw: bool = False) -> tuple[Span, ...]:
        """The scored gold intervals (deduplicated by interval, as `record_counts` keeps them in a set)."""
        return tuple(sorted({_borders(a, raw) for a in self.annotations if a.status == GOLD}))

    def labelled(self, *, raw: bool = False) -> tuple[tuple[int, int, str], ...]:
        """The scored gold intervals with their labels, which decide the generic words inside them."""
        return tuple(sorted({(*_borders(a, raw), a.label) for a in self.annotations if a.status == GOLD}))

    def ignored(self, *, raw: bool = False) -> tuple[Span, ...]:
        """Every ignored region: out-of-scope annotations, retired spans, the benchmark's own ignore spans."""
        return tuple(_borders(a, raw) for a in self.annotations if a.status in IGNORED_STATUSES)

    @property
    def moved(self) -> bool:
        """Whether any annotation's borders moved between the source and the scored gold."""
        return any((a.start, a.end) != (a.raw_start, a.raw_end) for a in self.annotations)


def _borders(annotation: Annotation, raw: bool) -> Span:
    return (annotation.raw_start, annotation.raw_end) if raw else (annotation.start, annotation.end)


def _interval(span: Mapping[str, object]) -> Span:
    start, end = span.get(START_KEY), span.get(END_KEY)
    if start is None or end is None:
        raise ValueError("annotation without offsets")
    return int(start), int(end)  # type: ignore[call-overload]


def document_gold(record: Mapping[str, object], benchmark: str, kinds: Collection[str] | None) -> DocumentGold:
    """The record's annotations with raw and scored borders, following `gold_anchor.anchor_record` step by step.

    `anchor_record` relabels, strips Privasis' label prefix, retires partial disclosures, anchors every span onto
    its value and retires spans that annotate no personal data; it keeps only the result. The same steps here keep,
    for every annotation, the borders it had after the relabel (the benchmark's own) next to the scored ones. The
    outcome is checked against `anchor_record` itself, so the two can never drift apart silently.
    """
    relabelled, _ = relabel_record(record, benchmark)
    prefixed = strip_record_prefixes(relabelled, benchmark)
    annotations: list[Annotation] = []
    seen: set[tuple[int, int, str]] = set()
    for original, span in zip(relabelled.get(SPANS_KEY) or (), prefixed.get(SPANS_KEY) or ()):  # type: ignore[call-overload]
        label = str(span.get(LABEL_KEY) or "")
        raw = _interval(original)
        if annotates_partial_disclosure(label, str(span.get(VALUE_KEY) or "")):
            annotations.append(Annotation(*_interval(span), *raw, label, RETIRED))
            continue
        anchored, _, _ = anchor_span(span)
        if annotates_non_pii(anchored, benchmark):
            annotations.append(Annotation(*_interval(anchored), *raw, label, RETIRED))
            continue
        start, end = _interval(anchored)
        if (start, end, label) in seen:
            continue
        seen.add((start, end, label))
        status = GOLD if kinds is None or label in kinds else OUT_OF_SCOPE
        annotations.append(Annotation(start, end, *raw, label, status))
    for span in prefixed.get(IGNORE_SPANS_KEY) or ():  # type: ignore[union-attr]
        annotations.append(Annotation(*_interval(span), *_interval(span), "", SUPPLIED_IGNORE))
    reference, _ = anchor_record(record, benchmark)
    expected_spans = sorted((*_interval(s), str(s.get(LABEL_KEY) or "")) for s in reference.get(SPANS_KEY) or ())  # type: ignore[union-attr]
    expected_ignored = sorted(_interval(s) for s in reference.get(IGNORE_SPANS_KEY) or ())  # type: ignore[union-attr]
    spans = sorted((a.start, a.end, a.label) for a in annotations if a.status in (GOLD, OUT_OF_SCOPE))
    ignored = sorted((a.start, a.end) for a in annotations if a.status in (RETIRED, SUPPLIED_IGNORE))
    if spans != expected_spans or ignored != expected_ignored:
        raise RuntimeError(f"document_gold drifted from gold_anchor.anchor_record on {record.get('sample_id')!r}")
    return DocumentGold(str(record["text"]), record.get("language"), tuple(annotations))


def _positions(spans: Iterable[Span], length: int) -> set[int]:
    """`selection._positions` without its import cycle: the union of the intervals, validated."""
    result: set[int] = set()
    for start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid selection/gold interval {(start, end)} for length {length}")
        result.update(range(start, end))
    return result


@dataclass(frozen=True)
class Layout:
    """The selection-independent half of `record_counts` for one document and one set of borders."""

    text: str
    content: frozenset[int]
    content_order: tuple[int, ...]
    content_index: Mapping[int, int]
    tokens: tuple[Span, ...]
    token_starts: tuple[int, ...]
    token_content: tuple[frozenset[int], ...]
    token_of: Mapping[int, int]
    gold: frozenset[int]
    ignore: frozenset[int]
    gold_intervals: tuple[Span, ...]
    gold_span_content: tuple[frozenset[int], ...]
    clean: tuple[bool, ...]
    gold_token_units: int

    def overlapping(self, start: int, end: int) -> list[int]:
        """Indices of the lexical tokens overlapping ``[start, end)`` (tokens are sorted and disjoint)."""
        k = max(bisect.bisect_right(self.token_starts, start) - 1, 0)
        found = []
        while k < len(self.tokens) and self.tokens[k][0] < end:
            if self.tokens[k][1] > start:
                found.append(k)
            k += 1
        return found

    def inside(self, start: int, end: int) -> list[int]:
        """Indices of the lexical tokens lying wholly inside ``[start, end)``."""
        return [t for t in self.overlapping(start, end) if start <= self.tokens[t][0] and self.tokens[t][1] <= end]


def layout(text: str, language: object, gold: Sequence[Span], ignored: Sequence[Span],
           tokens: Sequence[Span] | None = None, generic: Collection[int] = frozenset()) -> Layout:
    """Everything `record_counts` derives before it looks at the selection. `tokens` may be passed in once per text.

    ``generic`` are the characters of the generic words inside gold (`generic_tokens.scored_generic_positions`),
    which `record_counts` moves from the gold to the ignored region under the `ignore` policy (none under the default
    `count` policy); `document_layout` passes them.
    """
    length = len(text)
    generic = frozenset(generic)
    g = frozenset(_positions(sorted(gold), length) - generic)
    ignore = frozenset((_positions(ignored, length) | generic) - g)
    content_order = tuple(i for i, char in enumerate(text) if substantive(char))
    content = frozenset(content_order)
    tokens = tuple(lexical_tokens(text, language) if tokens is None else tokens)
    token_content = tuple(frozenset(range(a, b)) & content for a, b in tokens)
    token_of = {position: index for index, positions in enumerate(token_content) for position in positions}
    # A token is clean (can make a run a false positive) when no character of it, substantive or not, is gold.
    clean = tuple(not any(i in g for i in range(a, b)) for a, b in tokens)
    gold_intervals = tuple(sorted(gold))
    span_content = tuple(c for c in ((frozenset(range(a, b)) & content) - generic for a, b in gold_intervals) if c)
    lay = Layout(text, content, content_order, {p: k for k, p in enumerate(content_order)}, tokens,
                 tuple(a for a, _ in tokens), token_content, token_of, g, ignore, gold_intervals, span_content, clean, 0)
    # Gold token units as `record_counts` counts them: a token cut by a component border yields one unit per piece.
    units = {
        (frozenset(range(max(a, tokens[t][0]), min(b, tokens[t][1]))) & content) - generic
        for a, b in gold_intervals
        for t in lay.overlapping(a, b)
    }
    units.discard(frozenset())
    return replace(lay, gold_token_units=len(units))


def document_layout(doc: DocumentGold, tokens: Sequence[Span] | None = None, *, raw: bool = False) -> Layout:
    """`layout` of one document at its scored (or raw) borders, with the generic words inside gold left out under
    the `ignore` policy (`generic_tokens.generic_words_policy`)."""
    tokens = tuple(lexical_tokens(doc.text, doc.language) if tokens is None else tokens)
    generic = scored_generic_positions(doc.text, doc.labelled(raw=raw), tokens)
    return layout(doc.text, doc.language, doc.gold(raw=raw), doc.ignored(raw=raw), tokens, generic)


@dataclass(frozen=True)
class Run:
    """A maximal run of selected substantive characters outside gold (bridging punctuation and whitespace).

    `counted` runs touch a clean token and are span false positives; the others sit inside gold-bearing tokens
    (``Smith|'s``) and cost nothing.
    """

    positions: tuple[int, ...]
    tokens: tuple[int, ...]
    clean_tokens: tuple[int, ...]
    counted: bool

    @property
    def start(self) -> int:
        return self.positions[0]

    @property
    def end(self) -> int:
        return self.positions[-1] + 1


@dataclass(frozen=True)
class Score:
    """`record_counts`' precision counts of one selection, with the units behind them."""

    span_tp: int
    span_fp: int
    token_tp: int
    token_fp: int
    gold_span: int
    gold_token: int
    gold_char: int
    selected: frozenset[int]
    raw_selected: frozenset[int]
    runs: tuple[Run, ...]
    fp_tokens: tuple[int, ...]

    def counts(self) -> dict[str, int]:
        return dict(span_tp=self.span_tp, span_fp=self.span_fp, token_tp=self.token_tp, token_fp=self.token_fp,
                    gold_span=self.gold_span, gold_token=self.gold_token)


# The counts a cache row must reproduce, in `record_counts`' names.
RECONCILED_COUNTS = ("span_tp", "span_fp", "token_tp", "token_fp", "gold_span", "gold_token")


def score_document(lay: Layout, intervals: Iterable[Span]) -> Score:
    """`mask_coverage.record_counts` for span and token precision, keeping the runs and tokens it counts."""
    raw_selected = frozenset(_positions(intervals, len(lay.text)))
    selected = (raw_selected - lay.ignore) & lay.content
    token_tp = 0
    fp_tokens = []
    for index, positions in enumerate(lay.token_content):
        if positions & selected:
            if positions & lay.gold:
                token_tp += 1
            else:
                fp_tokens.append(index)
    outside = selected - lay.gold
    runs: list[Run] = []
    current: list[int] = []
    for position in [*lay.content_order, None]:
        if position is not None and position in outside:
            current.append(position)
            continue
        if current:
            tokens = tuple(sorted({lay.token_of[p] for p in current if p in lay.token_of}))
            clean_tokens = tuple(t for t in tokens if lay.clean[t])
            runs.append(Run(tuple(current), tokens, clean_tokens, bool(clean_tokens)))
            current = []
    return Score(
        span_tp=sum(bool(p & selected) for p in lay.gold_span_content),
        span_fp=sum(run.counted for run in runs),
        token_tp=token_tp,
        token_fp=len(fp_tokens),
        gold_span=len(lay.gold_span_content),
        gold_token=lay.gold_token_units,
        gold_char=len(lay.gold & lay.content),
        selected=selected,
        raw_selected=raw_selected,
        runs=tuple(runs),
        fp_tokens=tuple(fp_tokens),
    )


def widen_to_tokens(lay: Layout, intervals: Sequence[Span]) -> tuple[Span, ...]:
    """The selection plus every lexical token it selects a substantive character of, whole."""
    selected = (frozenset(_positions(intervals, len(lay.text))) - lay.ignore) & lay.content
    words = tuple(lay.tokens[t] for t, positions in enumerate(lay.token_content) if positions & selected)
    return (*intervals, *words)


def char_copy_probabilities(length: int, gate: Iterable[Sequence[float]]) -> list[float]:
    """Per character, the lowest P(copy) of the stored gate tokens covering it; `UNSTORED_P` where none does."""
    probabilities = [UNSTORED_P] * length
    for start, end, probability in gate:
        for i in range(int(start), int(end)):
            if probability < probabilities[i]:
                probabilities[i] = float(probability)
    return probabilities


def p_bin(probability: float) -> float:
    """Lower edge of the `P_EDGES` bin holding `probability`."""
    return P_EDGES[bisect.bisect_right(P_EDGES, probability) - 1]


def distance_bucket(distance: int | None) -> str:
    """Token distance to gold as a sortable bucket label."""
    if distance is None:
        return NO_GOLD
    if distance <= EXACT_DISTANCES:
        return f"{distance:02d}"
    for low, high in DISTANCE_RANGES:
        if distance <= high:
            return f"{low}-{high}"
    return FAR


def separator_class(text: str) -> str:
    if not text:
        return SEP_NONE
    if "\n" in text:
        return SEP_NEWLINE
    if any(char.isspace() for char in text):
        return SEP_SPACE
    if all(char in INWORD_PUNCT for char in text):
        return SEP_INWORD
    return SEP_PUNCT


def content_class(chars: str) -> str:
    kinds = {unicodedata.category(char)[0] for char in chars}
    if kinds <= {"N"}:
        return DIGITS
    if "N" not in kinds:
        return LETTERS
    return ALNUM


def case_class(chars: str) -> str:
    letters = [char for char in chars if unicodedata.category(char)[0] == "L"]
    if not letters:
        return NO_LETTERS
    cased = [char for char in letters if char.lower() != char.upper()]
    if not cased:
        return CASELESS
    if all(char.isupper() for char in cased):
        return UPPER if len(cased) > 1 else TITLE
    if cased[0].isupper():
        return TITLE
    return LOWER


def text_key(text: str) -> str:
    """Compatibility-folded, case-folded text with collapsed whitespace: the join key of the repeat lookups."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def render(text: str, gold: Collection[int], selected: Collection[int], ignored: Collection[int],
           start: int, end: int) -> str:
    """``text[start:end]`` with gold in ⟦⟧, ignored regions in ⟨⟩, selected characters in «» and line breaks as ⏎."""
    pieces: list[str] = []
    state = (False, False, False)
    for i in range(start, end):
        current = (i in gold, i in ignored, i in selected)
        if current != state:
            if state[2]:
                pieces.append(SELECTED_CLOSE)
            if state[1] and not current[1]:
                pieces.append(IGNORED_CLOSE)
            if state[0] and not current[0]:
                pieces.append(GOLD_CLOSE)
            if current[0] and not state[0]:
                pieces.append(GOLD_OPEN)
            if current[1] and not state[1]:
                pieces.append(IGNORED_OPEN)
            if current[2]:
                pieces.append(SELECTED_OPEN)
            state = current
        pieces.append(NEWLINE_MARK if text[i] == "\n" else text[i])
    if state[2]:
        pieces.append(SELECTED_CLOSE)
    if state[1]:
        pieces.append(IGNORED_CLOSE)
    if state[0]:
        pieces.append(GOLD_CLOSE)
    return "".join(pieces)


def _nearest(indices: Sequence[int], low: int, high: int) -> tuple[int | None, str | None, int | None]:
    """`(distance, side, index)` of the nearest of the sorted token `indices` to the token range `[low, high]`.

    Distance counts the lexical tokens strictly between, so a neighbour is 0. Side is where the run sits relative to
    it: ``left`` (the gold follows), ``right`` (the gold precedes), ``both`` on a tie.
    """
    if not indices:
        return None, None, None
    k = bisect.bisect_left(indices, low)
    candidates = []
    if k < len(indices):
        after = indices[k]
        candidates.append((max(after - high - 1, 0), "left", after))
    if k > 0:
        before = indices[k - 1]
        candidates.append((max(low - before - 1, 0), "right", before))
    best = min(candidate[0] for candidate in candidates)
    sides = [candidate for candidate in candidates if candidate[0] == best]
    if len(sides) == 2:
        return best, "both", sides[0][2]
    return sides[0]


@dataclass(frozen=True)
class DocumentFacts:
    """Per-document lookups the run and gold-span rows share across thresholds."""

    gold_tokens: tuple[int, ...]
    annotated_tokens: tuple[int, ...]
    token_labels: Mapping[int, str]
    annotation_token_labels: Mapping[int, tuple[str, str]]
    trimmed: tuple[tuple[Span, str, str, str], ...]
    repeat_keys: Mapping[str, tuple[str, str]]
    has_gold: bool


def document_facts(doc: DocumentGold, lay: Layout) -> DocumentFacts:
    text = doc.text
    gold_labels: dict[int, set[str]] = {}
    touching: dict[int, list[Annotation]] = {}
    for x in doc.annotations:
        for t in lay.overlapping(x.start, x.end):
            touching.setdefault(t, []).append(x)
            if x.status == GOLD:
                gold_labels.setdefault(t, set()).add(x.label)
    gold_tokens = tuple(t for t in range(len(lay.tokens)) if not lay.clean[t])
    token_labels = {t: "|".join(sorted(gold_labels.get(t, ()))) for t in gold_tokens}
    annotation_token_labels = {
        t: (first.status, first.label)
        for t, found in touching.items()
        for first in [min(found, key=lambda x: (x.status != GOLD, x.start))]
    }
    trimmed = []
    for x in doc.annotations:
        if x.raw_start < x.start:
            trimmed.append(((x.raw_start, x.start), "left", x.label, x.status))
        if x.end < x.raw_end:
            trimmed.append(((x.end, x.raw_end), "right", x.label, x.status))
    repeat_keys: dict[str, tuple[str, str]] = {}
    for x in sorted(doc.annotations, key=lambda x: x.status != GOLD):
        repeat_keys.setdefault(text_key(text[x.start:x.end]), (x.status, x.label))
        for t in lay.inside(x.start, x.end):
            if len(lay.token_content[t]) >= MIN_REPEAT_TOKEN_CHARS:
                a, b = lay.tokens[t]
                repeat_keys.setdefault(text_key(text[a:b]), (x.status, x.label))
    return DocumentFacts(gold_tokens, tuple(sorted(touching)), token_labels, annotation_token_labels,
                         tuple(trimmed), repeat_keys, bool(lay.gold & lay.content))


def _break(lay: Layout, score: Score, position: int | None) -> str:
    if position is None:
        return EDGE
    if position in lay.gold:
        return GOLD_SELECTED if position in score.selected else GOLD_UNSELECTED
    if position in lay.ignore:
        return IGNORED_SELECTED if position in score.raw_selected else IGNORED_UNSELECTED
    return COPIED


def _bracket(line_before: str, line_after: str) -> str | None:
    for name, (opening, closing) in BRACKETS.items():
        if line_before.rfind(opening) > line_before.rfind(closing) and closing in line_after:
            return name
    return None


def run_rows(doc: DocumentGold, lay: Layout, facts: DocumentFacts, score: Score, probabilities: Sequence[float],
             threshold: float) -> list[dict[str, object]]:
    """One row per run of `score`, false positive or absorbed, with every facet the notebook reads."""
    text = doc.text
    ignored_positions = lay.ignore
    runs_by_token = Counter(t for run in score.runs if run.counted for t in run.clean_tokens)
    rows = []
    for index, run in enumerate(score.runs):
        start, end = run.start, run.end
        k = lay.content_index[run.positions[0]]
        last = lay.content_index[run.positions[-1]]
        previous = lay.content_order[k - 1] if k > 0 else None
        following = lay.content_order[last + 1] if last + 1 < len(lay.content_order) else None
        left_sep = text[previous + 1:start] if previous is not None else text[:start]
        right_sep = text[end:following] if following is not None else text[end:]
        chars = "".join(text[p] for p in run.positions)
        word_tokens = run.clean_tokens or run.tokens
        low, high = (word_tokens[0], word_tokens[-1]) if word_tokens else (None, None)
        partial_left = partial_right = False
        if run.clean_tokens:
            first = lay.token_content[run.clean_tokens[0]] - ignored_positions
            final = lay.token_content[run.clean_tokens[-1]] - ignored_positions
            partial_left = any(p < start for p in first)
            partial_right = any(p >= end for p in final)
        position = (MIDDLE if partial_left and partial_right else SUFFIX if partial_left
                    else PREFIX if partial_right else WHOLE)
        if low is not None:
            gold_distance, side, nearest = _nearest(facts.gold_tokens, low, high)
            annotation_distance, _, nearest_annotation = _nearest(facts.annotated_tokens, low, high)
        else:
            gold_distance = side = nearest = annotation_distance = nearest_annotation = None
        gaps = [start - b if b <= start else a - end if a >= end else 0 for a, b in lay.gold_intervals]
        trimmed = next(((side_, label, status) for (a, b), side_, label, status in facts.trimmed
                        if any(a <= p < b for p in run.positions)), (None, None, None))
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        line_before = text[line_start:start]
        line_after = text[end:] if line_end < 0 else text[end:line_end]
        bracket = _bracket(line_before, line_after)
        left = _break(lay, score, previous)
        after_colon = line_before.rstrip().endswith(COLONS)
        has_letter = any(unicodedata.category(c)[0] == "L" for c in chars)
        field_label = has_letter and (FIELD_AFTER_RE.match(text, end) is not None
                                      or (bracket == ANGLE and TAG_OPEN_RE.search(line_before) is not None))
        word = text[lay.tokens[low][0]:lay.tokens[high][1]] if low is not None else text[start:end]
        run_key, word_key = text_key(text[start:end]), text_key(word)
        repeat = facts.repeat_keys.get(word_key) or facts.repeat_keys.get(run_key)
        stored = [probabilities[p] for p in run.positions]
        is_digits = content_class(chars) == DIGITS
        rows.append(dict(
            threshold=threshold, run=index, counted=run.counted, start=start, end=end,
            n_tokens=len(run.tokens), n_clean_tokens=len(run.clean_tokens), n_chars=len(run.positions),
            content=content_class(chars), case=case_class(chars), position=position,
            runs_in_word=max((runs_by_token[t] for t in run.clean_tokens), default=0),
            left_break=left, right_break=_break(lay, score, following),
            left_sep=separator_class(left_sep), right_sep=separator_class(right_sep),
            gold_distance=gold_distance, gold_side=side,
            gold_label=facts.token_labels.get(nearest) if nearest is not None else None,
            gold_char_gap=min(gaps) if gaps else None,
            annotation_distance=annotation_distance,
            annotation_status=(facts.annotation_token_labels[nearest_annotation][0]
                               if nearest_annotation is not None else None),
            annotation_label=(facts.annotation_token_labels[nearest_annotation][1]
                              if nearest_annotation is not None else None),
            raw_trim=trimmed[0], raw_label=trimmed[1], raw_status=trimmed[2],
            line_start=not any(unicodedata.category(c)[0] in "LN" for c in line_before),
            after_colon=after_colon, after_speaker=after_colon and left in GOLD_BREAKS | IGNORED_BREAKS,
            bracket=bracket, field_label=field_label,
            repeat_status=repeat[0] if repeat else None, repeat_label=repeat[1] if repeat else None,
            gender_word=word_key in GENDER_WORDS,
            age_expression=is_digits and (AGE_AFTER_RE.match(text, end) is not None
                                          or AGE_BEFORE_RE.search(text[max(0, start - 12):start]) is not None),
            min_p=min(stored), max_p=max(stored), has_gold=facts.has_gold,
            text=text[start:end], word=word, run_key=run_key, word_key=word_key,
            context=render(text, lay.gold, score.raw_selected & lay.content, ignored_positions,
                           max(0, start - CONTEXT_CHARS), min(len(text), end + CONTEXT_CHARS)),
        ))
    return rows


def fp_token_rows(lay: Layout, score: Score, threshold: float) -> list[dict[str, object]]:
    """One row per token false positive with the runs that touch it: removing a run's cause clears the token only
    when every run touching it goes."""
    runs_by_token: dict[int, list[int]] = {}
    for index, run in enumerate(score.runs):
        for t in run.tokens:
            runs_by_token.setdefault(t, []).append(index)
    rows = []
    for t in score.fp_tokens:
        a, b = lay.tokens[t]
        rows.append(dict(threshold=threshold, token=t, start=a, end=b, text=lay.text[a:b],
                         runs=runs_by_token.get(t, []),
                         counted_runs=[r for r in runs_by_token.get(t, []) if score.runs[r].counted]))
    return rows


def gold_span_rows(doc: DocumentGold, lay: Layout, score: Score, probabilities: Sequence[float],
                   threshold: float) -> list[dict[str, object]]:
    """One row per scored gold interval: its borders as written and as scored, its neighbours, whether the selection
    covers it, spills over either border into a clean word, abuts it without selecting it (the shift signature), and
    selects the part the anchoring cut off."""
    text = doc.text
    abut_left, abut_right = set(), set()
    for run in score.runs:
        if not run.counted:
            continue
        k, last = lay.content_index[run.positions[0]], lay.content_index[run.positions[-1]]
        if last + 1 < len(lay.content_order) and lay.content_order[last + 1] in lay.gold:
            abut_left.add(lay.content_order[last + 1])
        if k > 0 and lay.content_order[k - 1] in lay.gold:
            abut_right.add(lay.content_order[k - 1])
    rows = []
    for a, b in lay.gold_intervals:
        # The span's scored characters: under the `ignore` policy its generic words are out of gold, as in
        # `record_counts`.
        positions = frozenset(range(a, b)) & lay.content & lay.gold
        if not positions:
            continue
        mine = [x for x in doc.annotations if x.status == GOLD and (x.start, x.end) == (a, b)]
        raw_start, raw_end = min(x.raw_start for x in mine), max(x.raw_end for x in mine)
        before = bisect.bisect_right(lay.token_starts, a) - 1
        while before >= 0 and lay.tokens[before][1] > a:
            before -= 1
        after = bisect.bisect_left(lay.token_starts, b)
        left_token = lay.tokens[before] if before >= 0 else None
        right_token = lay.tokens[after] if after < len(lay.tokens) else None
        left_abut, right_abut = positions & abut_left, positions & abut_right
        outside_selected = score.selected - lay.gold
        value = text[a:b]
        rows.append(dict(
            threshold=threshold, start=a, end=b, raw_start=raw_start, raw_end=raw_end,
            label="|".join(sorted({x.label for x in mine})), value=value,
            left_token=text[left_token[0]:left_token[1]] if left_token else None,
            left_sep=separator_class(text[left_token[1]:a] if left_token else text[:a]),
            right_token=text[right_token[0]:right_token[1]] if right_token else None,
            right_sep=separator_class(text[b:right_token[0]] if right_token else text[b:]),
            selected=bool(positions & score.selected), full=positions <= score.selected,
            left_spill=bool(left_abut & score.selected), right_spill=bool(right_abut & score.selected),
            left_shift=bool(left_abut - score.selected), right_shift=bool(right_abut - score.selected),
            trimmed_left=text[raw_start:a], trimmed_right=text[b:raw_end],
            trimmed_left_selected=bool(frozenset(range(raw_start, a)) & outside_selected),
            trimmed_right_selected=bool(frozenset(range(b, raw_end)) & outside_selected),
            min_p=min(probabilities[p] for p in positions),
            max_p=max(probabilities[p] for p in positions),
            value_edge_space=value != value.strip(), value_newline="\n" in value,
        ))
    return rows


def distance_profile(lay: Layout, facts: DocumentFacts, probabilities: Sequence[float]) -> Counter[tuple[str, float]]:
    """Clean lexical tokens per (token distance to gold, P(copy) bin of the token's lowest-P character).

    A token is selected at copy threshold t exactly when that lowest P is under t, so the histogram gives
    P(selected | distance) at every bin edge and the gate's mean P(copy) by distance.
    """
    profile: Counter[tuple[str, float]] = Counter()
    for t, positions in enumerate(lay.token_content):
        if not lay.clean[t]:
            continue
        scorable = positions - lay.ignore
        if not scorable:
            continue
        distance, _, _ = _nearest(facts.gold_tokens, t, t)
        profile[(distance_bucket(distance), p_bin(min(probabilities[p] for p in scorable)))] += 1
    return profile


def annotation_keys(doc: DocumentGold, lay: Layout) -> Counter[tuple[str, str, str, str]]:
    """`(key, label, status, unit)` counts of the document's annotated values and their lexical tokens."""
    keys: Counter[tuple[str, str, str, str]] = Counter()
    for x in doc.annotations:
        if x.status == SUPPLIED_IGNORE:
            continue
        keys[(text_key(doc.text[x.start:x.end]), x.label, x.status, "value")] += 1
        for t in lay.inside(x.start, x.end):
            if len(lay.token_content[t]) >= MIN_REPEAT_TOKEN_CHARS:
                a, b = lay.tokens[t]
                keys[(text_key(doc.text[a:b]), x.label, x.status, "token")] += 1
    return keys


@dataclass(frozen=True)
class RecordDiagnosis:
    """Everything one record contributes at every threshold."""

    counts: Mapping[float, Mapping[str, int]]
    raw_counts: Mapping[float, Mapping[str, int]]
    widened_counts: Mapping[float, Mapping[str, int]]
    absorbed: Mapping[float, int]
    runs: list[dict[str, object]]
    tokens: list[dict[str, object]]
    gold_spans: list[dict[str, object]]
    profile: Counter[tuple[str, float]]
    annotation_keys: Counter[tuple[str, str, str, str]]


def diagnose_record(doc: DocumentGold, selections: Mapping[float, Sequence[Span]],
                    gate: Sequence[Sequence[float]]) -> RecordDiagnosis:
    """Score every threshold's selection of one document and collect its false positives, gold spans and profile.

    The selection must be the gate's own at each threshold (`selection.reconstruct`); it is checked against the
    stored P(copy) per character, which the distance profile relies on.
    """
    text = doc.text
    tokens = lexical_tokens(text, doc.language)
    lay = document_layout(doc, tokens)
    raw_lay = document_layout(doc, tokens, raw=True) if doc.moved else lay
    facts = document_facts(doc, lay)
    probabilities = char_copy_probabilities(len(text), gate)
    counts, raw_counts, widened_counts, absorbed = {}, {}, {}, {}
    runs, token_rows, span_rows = [], [], []
    for threshold, intervals in selections.items():
        score = score_document(lay, intervals)
        expected = frozenset(p for p in lay.content - lay.ignore if probabilities[p] < threshold)
        if score.selected != expected:
            raise RuntimeError(f"gate selection at {threshold} disagrees with the stored P(copy)")
        counts[threshold] = score.counts()
        raw_counts[threshold] = (score_document(raw_lay, intervals) if raw_lay is not lay else score).counts()
        widened_counts[threshold] = score_document(lay, widen_to_tokens(lay, intervals)).counts()
        absorbed[threshold] = sum(not run.counted for run in score.runs)
        runs.extend(run_rows(doc, lay, facts, score, probabilities, threshold))
        token_rows.extend(fp_token_rows(lay, score, threshold))
        span_rows.extend(gold_span_rows(doc, lay, score, probabilities, threshold))
    return RecordDiagnosis(counts, raw_counts, widened_counts, absorbed, runs, token_rows, span_rows,
                           distance_profile(lay, facts, probabilities), annotation_keys(doc, lay))
