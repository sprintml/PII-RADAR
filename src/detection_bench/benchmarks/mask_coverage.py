"""Source masking coverage, including source masks reconstructed from rewriter edits."""

from collections import Counter
from types import MappingProxyType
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
AVERAGINGS = ("micro", "macro_benchmark", "macro_document")


def included_system(system):
    """All system families can be evaluated as source maskers."""
    return True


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
    # Under the `ignore` generic-word policy only, generic words inside gold (the `Street` of an address, the `de la`
    # of `Rue de la Paix`, the `The` of `The Hague`) are scored like an ignored region: no gold unit needs them and
    # selecting them earns nothing. Under `count` (the default) `generic` is empty and every gold word is gold.
    generic = scored_generic_positions(text, labelled, tokens)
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

    return dict(
        span_precision=ratio(
            "span_tp", counts.get("span_tp", 0) + counts.get("span_fp", 0)
        ),
        token_precision=ratio(
            "token_tp", counts.get("token_tp", 0) + counts.get("token_fp", 0)
        ),
        **{
            f"{level}_{strict}_recall": ratio(
                f"{level}_{key}", counts.get(f"gold_{level}", 0)
            )
            for level in ("token", "span")
            for strict, key in [("strict", "full"), ("relaxed", "overlap")]
        },
    )


def f1(precision, recall):
    """Harmonic mean; an undefined precision (nothing selected) counts as zero."""
    precision = 0 if math.isnan(precision) else precision
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def f1_rates(values):
    """Strict and relaxed F1 per level from a precision/recall mapping."""
    return {
        f"{level}_{strictness}_f1": f1(
            values[f"{level}_precision"], values[f"{level}_{strictness}_recall"]
        )
        for level in LEVELS
        for strictness in ("strict", "relaxed")
    }


def aggregate(documents):
    totals, macro = Counter(), Counter()
    scored = scored_gold = 0
    for counts in documents:
        has_gold = bool(counts["gold_char"])
        scored_gold += has_gold
        scored += 1
        totals.update(counts)
        document = rates(counts)
        for key, value in {**document, **f1_rates(document)}.items():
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
# Benchmarks (or averagings) group precision, recall and F1 columns.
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
    return [
        (
            "--"
            if value is None
            else (
                bold(value)
                if value == ranked[0]
                else (
                    rf"\underline{{{value}}}"
                    if len(ranked) > 1 and value == ranked[1]
                    else value
                )
            )
        )
        for value in displayed
    ]


def _check_policy(frame, mode):
    if mode not in MODES:
        raise ValueError("mode must be strict or overlap")
    if not frame.scoring_policy.eq(POLICY).all():
        raise ValueError("Masking tables require mask coverage caches")


def with_mode_scores(frame, mode="strict", averaging="micro"):
    frame = frame.copy()
    strictness = MODES[mode]
    for level in LEVELS:
        recall = frame[f"{level}_{strictness}_recall_{averaging}"]
        if averaging == "micro":
            precision = frame[f"{level}_precision_micro"].fillna(0)
            denominator = precision + recall
            frame[f"{level}_f1_micro"] = (2 * precision * recall / denominator).where(
                denominator.ne(0), 0
            )
        else:
            # A document-level macro F1 is the mean of per-document F1, not a ratio of means.
            frame[f"{level}_f1_{averaging}"] = frame[
                f"{level}_{strictness}_f1_{averaging}"
            ]
        frame[f"{level}_recall_{averaging}"] = recall
    return frame


def _level_frame(groups, systems, dimmed_heads=(), *, dim_all=False):
    """String cells of one level's table: a (head, Precision/Recall/F1) column group, one row per system.

    `groups` maps a column-group head to `{metric: values over systems}`. Ranks run down a column, so the best
    system of a benchmark is bold and the runner-up underlined. Precision and F1 of heads in `dimmed_heads` are greyed; recall stays unchanged.
    `dim_all=True` optionally greys every metric.
    """
    from ..common.latex import NA_REP, grey
    from ..common.plot_utils import FANCY_NAMES

    cells = {}
    for head, values in groups.items():
        for metric, name in COLUMN_HEADS:
            column = _ranked_cells(values[metric])
            if head in dimmed_heads and (dim_all or metric != "recall"):
                column = [cell if cell == NA_REP else grey(cell) for cell in column]
            cells[(head, name)] = column
    frame = pd.DataFrame(
        cells,
        index=[FANCY_NAMES.get(system, system) for system in systems],
        columns=pd.MultiIndex.from_tuples(
            [(head, name) for head in groups for _, name in COLUMN_HEADS]
        ),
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


def _caption(level, mode, scope, extra="", categories=PER_SYSTEM_SCOPE_NOTE):
    """Shared caption of a masking table: what recall and F1 mean at this level."""
    unit = "token" if level == "token" else "span"
    spans = (
        (
            "Span precision counts the gold spans the selection touches as hits and, as false positives, the "
            "runs of selected substantive characters outside gold (bridging punctuation and whitespace, never "
            "gold) that cover a clean lexical token. "
        )
        if level == "span"
        else ""
    )
    return (
        f"{LEVEL_NAMES[level]}-level masking coverage ({scope}; {mode} mode); source selections (including explicitly enabled alignment estimates). "
        f"Recall is the share of gold {unit}s covered -- strict recall requires all substantive characters, "
        "overlap recall requires any -- and F1 is its harmonic mean with selection precision, which the "
        f"exported frames carry in full. {spans}{extra}{categories} Documents without in-scope gold "
        "contribute false positives outside gold and ignored regions; gold and evidence denominators "
        "are exported separately. Best bold, runner-up "
        "underlined; ranks use three-decimal values, including ties."
    )


def _pooled_scores(frame, systems, benchmarks, mode, level):
    """The last column group: the counts of `benchmarks` summed, then turned into rates.

    A system missing one of them has no comparable total, so its cells stay empty.
    """
    subset = frame[frame.scrubber.isin(systems) & frame.benchmark.isin(benchmarks)]
    totals = subset.groupby("scrubber")[list(POOLED_COUNTS)].sum()
    complete = {
        system
        for system in systems
        if set(benchmarks) <= set(subset.loc[subset.scrubber.eq(system), "benchmark"])
    }
    scores = {}
    for system in systems:
        if system not in complete:
            scores[system] = dict.fromkeys(dict(COLUMN_HEADS), math.nan)
            continue
        pooled = rates(totals.loc[system].to_dict())
        recall = pooled[f"{level}_{MODES[mode]}_recall"]
        scores[system] = {
            "precision": pooled[f"{level}_precision"],
            "recall": recall,
            "f1": f1(pooled[f"{level}_precision"], recall),
        }
    return {
        metric: [scores[system][metric] for system in systems]
        for metric, _ in COLUMN_HEADS
    }


def tables(frame, systems, mode="strict", *, label="tab:benchmark-masking"):
    """Micro tables per level and combined: benchmarks group precision, recall and F1; systems are rows.

    `label` is the LaTeX label prefix; the level is appended. The caption's category-scope sentence is read off the
    frame (`scope_note`), so an all-types frame is never captioned as per-system.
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
    pooled_names = ", ".join(heads[b] for b in pooled)
    tables = {}
    level_frames = {}
    for level in LEVELS:
        groups = {
            heads[benchmark]: {
                metric: [
                    (
                        subset.at[system, f"{level}_{metric}_micro"]
                        if system in subset.index
                        else math.nan
                    )
                    for system in systems
                ]
                for metric, _ in COLUMN_HEADS
            }
            for benchmark, subset in by_benchmark.items()
        }
        if pooled:
            groups[POOLED_HEAD] = _pooled_scores(frame, systems, pooled, mode, level)
        cells = _level_frame(groups, systems, dimmed_heads=dimmed)
        level_frames[level] = cells
        tables[level] = "% Requires xcolor\n" + latex_table(
            cells,
            escape_cells=False,
            caption=_caption(
                level,
                mode,
                "micro, per benchmark",
                extra=(
                    f"{POOLED_HEAD} sums the selection and gold counts of the complete-gold "
                    f"benchmarks ({pooled_names}) before taking the rates, so the large ones "
                    "dominate it; a system missing one of them has no total. "
                    if pooled
                    else ""
                )
                + (
                    "Grey SPY and Privasis precision and F1 use incomplete gold; these datasets are excluded from the "
                    "pooled column. "
                    if dimmed
                    else ""
                ),
                categories=categories,
            ),
            label=f"{label}-{level}",
        )
    for metric, title in COLUMN_HEADS:
        cells = pd.DataFrame(
            {
                (head, f"{LEVEL_NAMES[level]}"): level_frames[level][head, title]
                for head in groups
                for level in ("span", "token")
            }
        )
        cells.columns = pd.MultiIndex.from_tuples(cells.columns)
        cells.index.name = "Scrubber $\\downarrow$"
        tables[metric] = "% Requires xcolor\n" + latex_table(
            cells,
            escape_cells=False,
            caption=f"Span and token masking {title} ({mode} mode). "
            + categories
            + " Grey SPY and Privasis precision and F1 use incomplete gold. "
            "Micro avg (complete gold) pools counts, excluding SPY and Privasis; missing runs have no total. "
            "Best bold, runner-up underlined; ranks use three-decimal values, including ties.",
            label=f"{label}-{metric}",
        )
    return tables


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
            coverage[f"total_gold_{level}"] = sum(
                d["counts"][f"gold_{level}"] for d in docs
            )
            coverage[f"estimated_gold_{level}"] = sum(
                d["counts"][f"gold_{level}"] for d in docs if d["track"] == "estimated"
            )
            coverage[f"verified_gold_{level}"] = sum(
                d["counts"][f"gold_{level}"] for d in docs if d["track"] == "verified"
            )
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


def cross_benchmark(frame, systems, mode="strict", benchmarks=None):
    """Pool every benchmark per system over the documents the `full_population` rows scored.

    `micro` sums the selection and gold counts over all benchmarks before taking rates, so large benchmarks
    dominate. `macro_benchmark` is the unweighted mean of the per-benchmark micro precision, recall and F1, so
    every benchmark counts once. `macro_document` averages per-document scores over all scored documents of all
    benchmarks: precision includes all scored documents (undefined precision counts as zero); recall and F1
    include only documents with in-scope gold, as in `aggregate`.
    Every system must have every benchmark, otherwise the averages are not comparable.
    """
    _check_policy(frame, mode)
    subset = frame[frame.scrubber.isin(systems)]
    if benchmarks is not None:
        subset = subset[subset.benchmark.isin(benchmarks)]
    names = sorted(subset.benchmark.unique())
    missing = {
        system: sorted(
            set(names) - set(subset.loc[subset.scrubber.eq(system), "benchmark"])
        )
        for system in systems
    }
    missing = {
        system: gaps
        for system, gaps in missing.items()
        if gaps or system not in set(subset.scrubber)
    }
    if missing:
        raise ValueError(f"Incomplete benchmark grid: {missing}")
    if subset.duplicated(["benchmark", "scrubber"]).any():
        raise ValueError("Duplicate runs")
    categories = scope_note(subset)
    micro = with_mode_scores(subset, mode)
    document = with_mode_scores(subset, mode, averaging="macro")
    rows = []
    for system in systems:
        per_benchmark = micro[micro.scrubber.eq(system)]
        per_document = document[document.scrubber.eq(system)]
        base = {
            "scrubber": system,
            "mode": mode,
            "benchmarks": len(names),
            "benchmark_names": ",".join(names),
            "kind_scope": categories,
            "documents": int(per_benchmark.documents.sum()),
            "scored_documents": int(per_benchmark.scored_documents.sum()),
            "scored_gold_documents": int(per_benchmark.scored_gold_documents.sum()),
            "no_gold_documents": int(per_benchmark.no_gold_documents.sum()),
            "gold_token": int(per_benchmark.gold_token.sum()),
            "gold_span": int(per_benchmark.gold_span.sum()),
        }
        pooled = rates(per_benchmark[list(POOLED_COUNTS)].sum().to_dict())
        pooled_scores = {
            **{f"{level}_precision": pooled[f"{level}_precision"] for level in LEVELS},
            **{
                f"{level}_recall": pooled[f"{level}_{MODES[mode]}_recall"]
                for level in LEVELS
            },
        }
        pooled_scores.update(
            {
                f"{level}_f1": f1(
                    pooled_scores[f"{level}_precision"],
                    pooled_scores[f"{level}_recall"],
                )
                for level in LEVELS
            }
        )
        rows.append(dict(**base, averaging="micro", **pooled_scores))
        rows.append(
            dict(
                **base,
                averaging="macro_benchmark",
                **{
                    metric: per_benchmark[f"{metric}_micro"].fillna(0).mean()
                    for metric in TABLE_METRICS
                },
            )
        )

        def document_average(metric):
            weights = (
                per_document.scored_documents
                if metric.endswith("_precision")
                else per_document.scored_gold_documents
            )
            return (
                (per_document[f"{metric}_macro"].fillna(0) * weights).sum()
                / weights.sum()
                if weights.sum()
                else math.nan
            )

        rows.append(
            dict(
                **base,
                averaging="macro_document",
                **{metric: document_average(metric) for metric in TABLE_METRICS},
            )
        )
    return pd.DataFrame(rows)


def cross_benchmark_table(
    summary, systems, *, label, caption_scope, dim_precision=False
):
    """One LaTeX float per level from a `cross_benchmark` frame: averagings as column groups, systems as rows."""
    from ..common.latex import latex_table

    if summary.benchmark_names.nunique() != 1 or summary["mode"].nunique() != 1:
        raise ValueError("Cross-benchmark summary mixes benchmark sets or modes")
    mode = summary["mode"].iloc[0]
    # Summaries written before the scope column existed were all per-system.
    categories = (
        summary["kind_scope"].iloc[0]
        if "kind_scope" in summary
        else PER_SYSTEM_SCOPE_NOTE
    )
    if "kind_scope" in summary and summary["kind_scope"].nunique() != 1:
        raise ValueError("Cross-benchmark summary mixes category scopes")
    averaging_names = {
        "micro": "Micro (pooled counts)",
        "macro_benchmark": "Macro over benchmarks",
        "macro_document": "Macro over documents",
    }
    blocks = {
        averaging: summary[summary.averaging.eq(averaging)].set_index("scrubber")
        for averaging in AVERAGINGS
    }
    benchmarks = summary.benchmarks.iloc[0]
    documents = summary.loc[summary.averaging.eq("micro"), "documents"].iloc[0]
    tables = {}
    for level in LEVELS:
        groups = {
            averaging_names[averaging]: {
                metric: [
                    (
                        block.at[system, f"{level}_{metric}"]
                        if system in block.index
                        else math.nan
                    )
                    for system in systems
                ]
                for metric, _ in COLUMN_HEADS
            }
            for averaging, block in blocks.items()
        }
        cells = _level_frame(
            groups,
            systems,
            dimmed_heads=set(averaging_names.values()) if dim_precision else (),
            dim_all=False,
        )
        tables[level] = "% Requires xcolor\n" + latex_table(
            cells,
            escape_cells=False,
            caption=_caption(
                level,
                mode,
                f"across {benchmarks} benchmarks, {caption_scope}, "
                f"{documents:,} input documents per system",
                extra="Micro pools selection and gold counts over all benchmarks before taking "
                "rates; macro over benchmarks is the unweighted mean of the per-benchmark "
                "micro scores; macro over documents averages per-document scores over all "
                "scored documents for precision and only documents with in-scope gold for recall and F1. "
                + (
                    "Grey precision and F1 pool incomplete SPY and Privasis gold. "
                    if dim_precision
                    else ""
                ),
                categories=categories,
            ),
            label=f"{label}-{level}",
        )
    return tables
