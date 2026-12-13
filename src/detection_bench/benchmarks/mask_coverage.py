"""Source masking coverage, including source masks reconstructed from rewriter edits."""

from collections import Counter
from types import MappingProxyType
from typing import NamedTuple
import math

import pandas as pd

from .entity_replacement import lexical_tokens, substantive
from .generic_tokens import scored_generic_positions
from .gold_anchor import anchor_record

POLICY = "mask_coverage_v1"
METRICS = (
    "span_precision",
    "token_precision",
    "token_strict_recall",
    "token_relaxed_recall",
    "span_strict_recall",
    "span_relaxed_recall",
)
F1_METRICS = tuple(
    f"{level}_{strictness}_f1"
    for level in ("token", "span")
    for strictness in ("strict", "relaxed")
)
LEVELS = ("token", "span")
MODES = {"strict": "strict", "overlap": "relaxed"}
# Counts whose sums across benchmarks reproduce the pooled (micro) rates.
POOLED_COUNTS = (
    "span_tp",
    "span_fp",
    "token_tp",
    "token_fp",
    "gold_token",
    "gold_span",
    "token_full",
    "token_overlap",
    "span_full",
    "span_overlap",
)


def included_system(system):
    """All system families can be evaluated as source maskers."""
    return True


class ScoredDocument(NamedTuple):
    """What every mask-coverage count of one record is read off."""

    text: str
    gold: set  # the in-scope gold intervals
    labelled: list  # the same, `(start, end, label)`, one per annotation
    tokens: list  # the lexical tokens
    generic: frozenset  # generic words inside gold, set aside under the `ignore` policy only
    gold_positions: set
    content: set  # the substantive characters
    selected: set  # the selected substantive characters outside ignored regions


def scored_document(record, benchmark, kinds, evidence):
    """Gold, ignored regions and selection of one record; a gold kind outside `kinds` is an ignored region."""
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
    # Under the `ignore` generic-word policy only, generic words inside gold (the `Street` of an address, the `de la`
    # of `Rue de la Paix`, the `The` of `The Hague`) are scored like an ignored region: no gold unit needs them and
    # selecting them earns nothing. Under `count` (the default) `generic` is empty and every gold word is gold.
    generic = scored_generic_positions(text, labelled, tokens)
    g = _positions(sorted(gold), len(text)) - generic
    ignore = (_positions(ignored, len(text)) | generic) - g
    content = {i for i, char in enumerate(text) if substantive(char)}
    selected = (_positions(evidence.intervals, len(text)) - ignore) & content
    return ScoredDocument(text, gold, labelled, tokens, generic, g, content, selected)


def gold_units(intervals, tokens, content, generic):
    """The span units (substantive characters per gold span) and token units of `intervals`.

    Supplied component boundaries can split a lexical token, so a token unit is the part of a token inside one span;
    nested annotations deduplicate at token level. Units of generic words only are dropped.
    """
    spans = [unit for a, b in sorted(intervals) if (unit := (set(range(a, b)) & content) - generic)]
    token_units = {
        (frozenset(range(max(a, x), min(b, y))) & content) - generic
        for a, b in intervals
        for x, y in tokens
        if a < y and x < b
    }
    token_units.discard(frozenset())
    return spans, token_units


def record_counts(record, benchmark, kinds, evidence):
    doc = scored_document(record, benchmark, kinds, evidence)
    tokens, g, content, selected = doc.tokens, doc.gold_positions, doc.content, doc.selected
    spans, token_gold = gold_units(doc.gold, tokens, content, doc.generic)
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
    counts = dict(
        span_tp=sum(bool(p & selected) for p in spans),
        span_fp=sum(any(run & token for token in clean_tokens) for run in false_runs),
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

    result = {
        f"{level}_precision": ratio(f"{level}_tp", counts.get(f"{level}_tp", 0) + counts.get(f"{level}_fp", 0))
        for level in ("span", "token")
    }
    for level in ("token", "span"):
        for strict, key in [("strict", "full"), ("relaxed", "overlap")]:
            result[f"{level}_{strict}_recall"] = ratio(f"{level}_{key}", counts.get(f"gold_{level}", 0))
    return result


def f1(precision, recall):
    """Harmonic mean; an undefined precision (nothing selected) counts as zero."""
    precision = 0 if math.isnan(precision) else precision
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def aggregate(documents):
    totals, macro = Counter(), Counter()
    scored = scored_gold = 0
    for counts in documents:
        has_gold = bool(counts["gold_char"])
        scored_gold += has_gold
        scored += 1
        totals.update(counts)
        document = rates(counts)
        # A document-level macro F1 is the mean of per-document F1, not a ratio of means.
        document.update(
            {
                f"{level}_{strictness}_f1": f1(
                    document[f"{level}_precision"], document[f"{level}_{strictness}_recall"]
                )
                for level in LEVELS
                for strictness in ("strict", "relaxed")
            }
        )
        for key, value in document.items():
            if has_gold or key.endswith("_precision"):
                macro[key] += 0 if math.isnan(value) else value
    denominators = {
        k: scored if k.endswith("_precision") else scored_gold
        for k in METRICS + F1_METRICS
    }
    return {
        **dict(totals),
        **{f"{k}_micro": v for k, v in rates(totals).items()},
        **{
            f"{k}_macro": macro[k] / n if n else math.nan
            for k, n in denominators.items()
        },
        "scored_documents": scored,
        "scored_gold_documents": scored_gold,
        "no_gold_documents": scored - scored_gold,
        "excluded_no_gold_documents": 0,
    }


TABLE_METRICS = (
    "token_precision",
    "token_recall",
    "token_f1",
    "span_precision",
    "span_recall",
    "span_f1",
)
# Benchmarks group precision, recall and F1 columns.
COLUMN_HEADS = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
LEVEL_NAMES = MappingProxyType({"token": "Token", "span": "Span"})
# Head of the trailing column group: the counts of the complete-gold benchmarks pooled into one rate. SPY and
# Privasis stay out of it, so its precision -- and with it its F1 -- is read like the rest of the table.
POOLED_HEAD = "Micro avg"
# Short column-group heads; a benchmark missing here keeps its key.
BENCHMARK_HEADS = MappingProxyType(
    {
        "nemotron_test": "Nemotron",
        "pii_masking_300k_validation": "300k",
        "redact_full": "REDACT",
        "privasis_zero_hard": "Privasis hard",
        "privasis_zero_vanilla": "Privasis vanilla",
        "spy_legal": "SPY legal",
        "spy_medical": "SPY medical",
        "finer_test": "FiNER",
    }
)


def _ranked_cells(values):
    """Three-decimal cells; best bold, second underlined, missing as `--`."""
    from ..common.latex import bold

    displayed = [None if pd.isna(v) else f"{v:.3f}" for v in values]
    ranked = sorted({v for v in displayed if v is not None}, key=float, reverse=True)
    cells = []
    for value in displayed:
        if value is None:
            cells.append("--")
        elif value == ranked[0]:
            cells.append(bold(value))
        elif len(ranked) > 1 and value == ranked[1]:
            cells.append(rf"\underline{{{value}}}")
        else:
            cells.append(value)
    return cells


def _check_policy(frame, mode):
    if mode not in MODES:
        raise ValueError("mode must be strict or overlap")
    if not frame.scoring_policy.eq(POLICY).all():
        raise ValueError("Masking tables require mask coverage caches")


def with_mode_scores(frame, mode="strict"):
    """`frame` with the micro recall of `mode` as `{level}_recall_micro` and its F1 with the micro precision."""
    frame = frame.copy()
    for level in LEVELS:
        recall = frame[f"{level}_{MODES[mode]}_recall_micro"]
        precision = frame[f"{level}_precision_micro"].fillna(0)
        denominator = precision + recall
        frame[f"{level}_f1_micro"] = (2 * precision * recall / denominator).where(
            denominator.ne(0), 0
        )
        frame[f"{level}_recall_micro"] = recall
    return frame


def _level_frame(groups, systems, dimmed_heads=()):
    """String cells of one level's table: a (head, Precision/Recall/F1) column group, one row per system.

    `groups` maps a column-group head to `{metric: values over systems}`. Ranks run down a column, so the best
    system of a benchmark is bold and the runner-up underlined. Precision and F1 of heads in `dimmed_heads` are
    greyed; recall stays unchanged.
    """
    from ..common.latex import NA_REP, grey
    from ..common.plot_utils import FANCY_NAMES

    cells = {}
    for head, values in groups.items():
        for metric, name in COLUMN_HEADS:
            column = _ranked_cells(values[metric])
            if head in dimmed_heads and metric != "recall":
                column = [cell if cell == NA_REP else grey(cell) for cell in column]
            cells[(head, name)] = column
    frame = pd.DataFrame(
        cells,
        index=[FANCY_NAMES.get(system, system) for system in systems],
        columns=pd.MultiIndex.from_tuples(list(cells)),
    )
    frame.index.name = "System"
    return frame


# Caption sentences for the category scope a `full_population` frame was scored under.
PER_SYSTEM_SCOPE_NOTE = "Category scopes are per system."
ALL_TYPES_SCOPE_NOTE = (
    "Every gold category counts, whatever a system claims (untouched benchmark annotations, "
    "minus the shared ignored regions)."
)


def scope_note(frame):
    """The caption sentence describing the category scope of a `full_population` frame.

    A frame without a `scope_policy` column (unit-test frames, older exports) is read as per-system. A `common`
    scope with no `kinds` is the all-types run; a common scope with kinds names their count. Mixed scopes are an error.
    """
    if "scope_policy" not in frame or frame.empty:
        return PER_SYSTEM_SCOPE_NOTE
    policies = set(frame.scope_policy.fillna("per_scrubber"))
    if len(policies) != 1:
        raise ValueError(f"Mixed category scopes: {sorted(policies)}")
    policy = policies.pop()
    if policy == "per_scrubber":
        return PER_SYSTEM_SCOPE_NOTE
    if policy != "common":
        raise ValueError(f"Unknown scope policy: {policy}")
    kinds = frame["kinds"] if "kinds" in frame else pd.Series([None] * len(frame))
    if kinds.isna().all():
        return ALL_TYPES_SCOPE_NOTE
    sizes = {len(k) for k in kinds if k is not None}
    if len(sizes) != 1:
        raise ValueError("Mixed common category scopes")
    return f"Category scope is the shared set of {sizes.pop()} kinds."


def _pooled_scores(frame, systems, benchmarks, mode, level):
    """The last column group: the counts of `benchmarks` summed, then turned into rates.

    A system missing one of them has no comparable total, so its cells stay empty.
    """
    subset = frame[frame.scrubber.isin(systems) & frame.benchmark.isin(benchmarks)]
    totals = subset.groupby("scrubber")[list(POOLED_COUNTS)].sum()
    scores = {}
    for system in systems:
        if not set(benchmarks) <= set(subset.loc[subset.scrubber.eq(system), "benchmark"]):
            scores[system] = dict.fromkeys(dict(COLUMN_HEADS), math.nan)
            continue
        pooled = rates(totals.loc[system].to_dict())
        precision = pooled[f"{level}_precision"]
        recall = pooled[f"{level}_{MODES[mode]}_recall"]
        scores[system] = {"precision": precision, "recall": recall, "f1": f1(precision, recall)}
    return {
        metric: [scores[system][metric] for system in systems]
        for metric, _ in COLUMN_HEADS
    }


def tables(frame, systems, mode="strict", *, label="tab:benchmark-masking"):
    """Micro tables per level and per metric: benchmarks group the columns; systems are rows.

    `label` is the LaTeX label prefix; the level (or metric) is appended. The caption's category-scope sentence is
    read off the frame (`scope_note`), so an all-types frame is never captioned as per-system.
    """
    _check_policy(frame, mode)
    from ..common.latex import latex_table
    from .registry import SINGLE_PERSON_BENCHMARKS

    categories = scope_note(frame)
    frame = with_mode_scores(frame, mode)
    benchmarks = sorted(frame.benchmark.unique())
    heads = {
        benchmark: BENCHMARK_HEADS.get(benchmark, benchmark) for benchmark in benchmarks
    }
    by_benchmark = {
        benchmark: frame[frame.benchmark.eq(benchmark)].set_index("scrubber")
        for benchmark in benchmarks
    }
    dimmed = {heads[b] for b in benchmarks if b in SINGLE_PERSON_BENCHMARKS}
    # The pooled column leaves the incomplete SPY and Privasis gold out, so its F1 is read like the rest.
    pooled = [b for b in benchmarks if b not in SINGLE_PERSON_BENCHMARKS]
    extra = ""
    if pooled:
        extra += (
            f"{POOLED_HEAD} sums the selection and gold counts of the complete-gold "
            f"benchmarks ({', '.join(heads[b] for b in pooled)}) before taking the rates, so the large ones "
            "dominate it; a system missing one of them has no total. "
        )
    if dimmed:
        extra += (
            "Grey SPY and Privasis precision and F1 use incomplete gold; these datasets are excluded from the "
            "pooled column. "
        )
    result = {}
    level_frames = {}
    for level in LEVELS:
        groups = {
            heads[benchmark]: {
                metric: [
                    subset.at[system, f"{level}_{metric}_micro"] if system in subset.index else math.nan
                    for system in systems
                ]
                for metric, _ in COLUMN_HEADS
            }
            for benchmark, subset in by_benchmark.items()
        }
        if pooled:
            groups[POOLED_HEAD] = _pooled_scores(frame, systems, pooled, mode, level)
        level_frames[level] = _level_frame(groups, systems, dimmed_heads=dimmed)
        spans = (
            "Span precision counts the gold spans the selection touches as hits and, as false positives, the "
            "runs of selected substantive characters outside gold (bridging punctuation and whitespace, never "
            "gold) that cover a clean lexical token. "
            if level == "span"
            else ""
        )
        caption = (
            f"{LEVEL_NAMES[level]}-level masking coverage (micro, per benchmark; {mode} mode); source selections "
            "(including explicitly enabled alignment estimates). "
            f"Recall is the share of gold {level}s covered -- strict recall requires all substantive characters, "
            "overlap recall requires any -- and F1 is its harmonic mean with selection precision, which the "
            f"exported frames carry in full. {spans}{extra}{categories} Documents without in-scope gold "
            "contribute false positives outside gold and ignored regions; gold and evidence denominators "
            "are exported separately. Best bold, runner-up "
            "underlined; ranks use three-decimal values, including ties."
        )
        result[level] = "% Requires xcolor\n" + latex_table(
            level_frames[level], escape_cells=False, caption=caption, label=f"{label}-{level}"
        )
    for metric, title in COLUMN_HEADS:
        cells = pd.DataFrame(
            {
                (head, LEVEL_NAMES[level]): level_frames[level][head, title]
                for head in groups
                for level in ("span", "token")
            }
        )
        cells.columns = pd.MultiIndex.from_tuples(cells.columns)
        cells.index.name = "Scrubber $\\downarrow$"
        result[metric] = "% Requires xcolor\n" + latex_table(
            cells,
            escape_cells=False,
            caption=f"Span and token masking {title} ({mode} mode). "
            + categories
            + " Grey SPY and Privasis precision and F1 use incomplete gold. "
            "Micro avg (complete gold) pools counts, excluding SPY and Privasis; missing runs have no total. "
            "Best bold, runner-up underlined; ranks use three-decimal values, including ties.",
            label=f"{label}-{metric}",
        )
    return result


def summary_frame(results):
    import gzip
    import json
    from . import selection

    rows = []
    for result in results:
        with gzip.open(result["records_path"], "rt") as stream:
            docs = [json.loads(line) for line in stream]
        scores = aggregate(
            d["counts"] for d in docs if d["track"] in ("verified", "estimated")
        )
        coverage = {}
        for level in selection.LEVELS:
            key = f"gold_{level}"
            coverage[f"total_{key}"] = sum(d["counts"][key] for d in docs)
            for track in ("estimated", "verified"):
                coverage[f"{track}_{key}"] = sum(d["counts"][key] for d in docs if d["track"] == track)
        rows.append(
            dict(
                benchmark=result["benchmark"],
                scrubber=result["scrubber"],
                scoring_policy=result["header"]["scoring_policy"],
                include_estimated=True,
                kinds=result["header"]["kinds"],
                documents=sum(result["records"].values()),
                verified_documents=result["records"].get("verified", 0),
                estimated_documents=result["records"].get("estimated", 0),
                unavailable_documents=result["records"].get("unavailable", 0),
                incomplete_gold=result["benchmark"]
                in selection.SINGLE_PERSON_BENCHMARKS,
                **coverage,
                **scores,
            )
        )
    return pd.DataFrame(rows)
