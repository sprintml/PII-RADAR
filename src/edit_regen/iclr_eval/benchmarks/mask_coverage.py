# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections import Counter
import math
from .entity_replacement import lexical_tokens, substantive
from .generic_tokens import generic_positions
from .gold_anchor import anchor_record
METRICS = ('span_precision', 'token_precision', 'token_strict_recall', 'token_relaxed_recall', 'span_strict_recall', 'span_relaxed_recall')
F1_METRICS = tuple((f'{level}_{strictness}_f1' for level in ('token', 'span') for strictness in ('strict', 'relaxed')))
LEVELS = ('token', 'span')
# Counts whose sums across benchmarks reproduce the pooled (micro) rates.
POOLED_COUNTS = ('span_tp', 'span_fp', 'token_tp', 'token_fp', 'gold_token', 'gold_span', 'token_full', 'token_overlap', 'span_full', 'span_overlap')
# Head of the trailing column group: the counts of the complete-gold benchmarks pooled into one rate. SPY and
# Privasis stay out of it, so its precision -- and with it its F1 -- is read like the rest of the table.
POOLED_HEAD = 'Micro avg'

def record_counts(record, benchmark, kinds, evidence):
    from .selection import _positions

    anchored, _ = anchor_record(record, benchmark)
    text = record["text"]
    gold, labelled, ignored = set(), [], []
    for span in anchored.get("spans", []):
        interval = (int(span["start"]), int(span["end"]))
        if kinds is None or span["label"] in kinds:
            gold.add(interval)
            labelled.append((*interval, span["label"]))
        else:
            ignored.append(interval)
    ignored.extend(
        (int(s["start"]), int(s["end"])) for s in anchored.get("ignore_spans", [])
    )
    tokens = lexical_tokens(text, record.get("language"))
    # Generic words inside gold (the `Street` of an address, the `de la` of `Rue de la Paix`, the `The` of `The
    # Hague`) are scored like an ignored region: no gold unit needs them and selecting them earns nothing.
    generic = generic_positions(text, labelled, tokens)
    g = _positions(sorted(gold), len(text)) - generic
    ignore = (_positions(ignored, len(text)) | generic) - g
    selected = _positions(evidence.intervals, len(text)) - ignore
    content = {i for i, char in enumerate(text) if substantive(char)}
    selected &= content
    # Supplied component boundaries can split a lexical token. Deduplicate nested
    # annotations at token level; never manufacture components from address text.
    token_gold = {
        (frozenset(range(max(a, x), min(b, y))) & content) - generic
        for a, b in gold
        for x, y in tokens
        if a < y and x < b
    }
    token_gold.discard(frozenset())
    spans = [(set(range(a, b)) & content) - generic for a, b in sorted(gold)]
    spans = [p for p in spans if p]
    hits = fp = 0
    for a, b in tokens:
        positions = set(range(a, b)) & content
        if positions & selected:
            if positions & g:
                hits += 1
            else:
                fp += 1
    # Span precision reads gold spans as its hits and clean runs as its misses. A gold span touched by the
    # selection is a hit. A false positive is a maximal run of selected substantive characters outside every gold
    # span (bridging punctuation and whitespace, broken by gold or by copied substantive characters) that covers a
    # lexical token with no gold in it. Runs never bridge across gold, so a selection that spills from gold into
    # clean text pays for the clean text, and selecting a whole document is not a perfect score.
    outside = selected - g
    clean_tokens = [
        set(range(a, b)) & content for a, b in tokens if not set(range(a, b)) & g
    ]
    false_runs = []
    run = set()
    for position in sorted(content):
        if position in outside:
            run.add(position)
        elif run:
            false_runs.append(run)
            run = set()
    if run:
        false_runs.append(run)
    span_fp = sum(any(run & token for token in clean_tokens) for run in false_runs)
    span_hits = sum(bool(p & selected) for p in spans)
    counts = dict(
        span_tp=span_hits,
        span_fp=span_fp,
        token_tp=hits,
        token_fp=fp,
        gold_token=len(token_gold),
        gold_span=len(spans),
        gold_char=len(g & content),
        char_tp=len(selected & g),
        char_fp=len(selected - g),
    )
    for level, units in [("token", token_gold), ("span", spans)]:
        full = sum(p <= selected for p in units)
        overlap = sum(bool(p & selected) for p in units)
        counts.update(
            {
                f"{level}_full": full,
                f"{level}_overlap": overlap,
                f"{level}_partial": overlap - full,
                f"{level}_fn": len(units) - full,
            }
        )
    counts.update(
        char_fn=counts["gold_char"] - counts["char_tp"],
        gold_spans=len(spans),
        inserted_tokens=evidence.inserted_tokens,
    )
    return counts

def rates(counts):

    def ratio(a, b):
        return counts.get(a, 0) / b if b else math.nan
    return dict(span_precision=ratio('span_tp', counts.get('span_tp', 0) + counts.get('span_fp', 0)), token_precision=ratio('token_tp', counts.get('token_tp', 0) + counts.get('token_fp', 0)), **{f'{level}_{strict}_recall': ratio(f'{level}_{key}', counts.get(f'gold_{level}', 0)) for level in ('token', 'span') for strict, key in [('strict', 'full'), ('relaxed', 'overlap')]})

def f1(precision, recall):
    """Harmonic mean; an undefined precision (nothing selected) counts as zero."""
    precision = 0 if math.isnan(precision) else precision
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

def f1_rates(values):
    """Strict and relaxed F1 per level from a precision/recall mapping."""
    return {f'{level}_{strictness}_f1': f1(values[f'{level}_precision'], values[f'{level}_{strictness}_recall']) for level in LEVELS for strictness in ('strict', 'relaxed')}

def aggregate(documents):
    totals, macro = (Counter(), Counter())
    scored = scored_gold = 0
    for counts in documents:
        has_gold = bool(counts['gold_char'])
        scored_gold += has_gold
        scored += 1
        totals.update(counts)
        document = rates(counts)
        for key, value in {**document, **f1_rates(document)}.items():
            if has_gold or key.endswith('_precision'):
                macro[key] += 0 if math.isnan(value) else value
    denominators = {k: scored if k.endswith('_precision') else scored_gold for k in METRICS + F1_METRICS}
    return {**dict(totals), **{f'{k}_micro': v for k, v in rates(totals).items()}, **{f'{k}_macro': macro[k] / n if n else math.nan for k, n in denominators.items()}, 'scored_documents': scored, 'scored_gold_documents': scored_gold, 'no_gold_documents': scored - scored_gold, 'excluded_no_gold_documents': 0}
