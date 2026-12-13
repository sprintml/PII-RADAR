"""Tables and figures of `notebooks/masking_precision_diagnosis.ipynb`, read off the frames
`commands.diagnose_masking_precision` writes (`precision_diagnosis` says what every column means).

Precision is always recomputed from summed counts, never averaged, so every rate here reproduces the masking
table's micro cell of the same benchmark and threshold. The complete-gold pool sums Nemotron, 300k and REDACT, as
the table's *Micro avg* column does.

Causes are assigned in a fixed priority (`CAUSES`), each run to the first that applies, so a cross-tab sums to the
false positives; `removal_gains` removes one cause at a time and leaves the rest standing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import precision_diagnosis as diag

BENCHMARK_NAMES: Mapping[str, str] = MappingProxyType(
    {"nemotron_test": "Nemotron", "pii_masking_300k_validation": "300k", "redact_full": "REDACT"}
)
POOLED = "Complete gold"
RUN_KEYS = ["benchmark", "line", "threshold", "run"]
COUNTS = ["span_tp", "span_fp", "token_tp", "token_fp"]

# Causes in priority order: a run takes the first that applies.
ANCHOR_TRIM = "anchoring trim"
GOLD_BORDER = "gold border"
SCOPE_BORDER = "out-of-scope border"
GENDER_AGE = "gender / age word"
MARKUP = "field label / markup"
NUMBER = "number"
GOLD_MISS = "annotated as gold elsewhere"
OUT_OF_SCOPE_KIND = "annotated out of scope elsewhere"
OTHER = "other word"
CAUSES: tuple[str, ...] = (ANCHOR_TRIM, GOLD_BORDER, SCOPE_BORDER, GENDER_AGE, MARKUP, NUMBER, GOLD_MISS,
                           OUT_OF_SCOPE_KIND, OTHER)
CAUSE_NOTES: Mapping[str, str] = MappingProxyType({
    ANCHOR_TRIM: "inside the annotation as written, in the part `gold_anchor` cut off (honorific, unit, label word)",
    GOLD_BORDER: "touches gold on either side across punctuation / whitespace only (spill past a gold border)",
    SCOPE_BORDER: "touches an ignored annotation (unclaimed kind, retired span) on either side",
    GENDER_AGE: "a gendered word or an age expression (profile fields outside the scored taxonomy)",
    MARKUP: "a key or field label (`State:`, `\"city\":`, `user=`), or a word inside <...>, [...], {...}",
    NUMBER: "digits only (amounts, quantities, timestamp / id / version digits)",
    GOLD_MISS: "the same word is annotated as scored gold elsewhere in the benchmark (3+ letters, 2+ caseless)",
    OUT_OF_SCOPE_KIND: "the same word is annotated elsewhere, but only under an unclaimed or retired label",
    OTHER: "anything else",
})
MARKUP_BRACKETS = frozenset({"angle", "square", "curly"})

# Shape of a run: one whole word, part of one word, or several words.
WHOLE_WORD = "one whole word"
WORD_PART = "part of one word"
MULTI_WORD = "several words"
SHAPES: tuple[str, ...] = (WHOLE_WORD, WORD_PART, MULTI_WORD)

DISTANCE_ORDER: tuple[str, ...] = (
    *(f"{d:02d}" for d in range(diag.EXACT_DISTANCES + 1)),
    *(f"{low}-{high}" for low, high in diag.DISTANCE_RANGES),
    diag.FAR,
    diag.NO_GOLD,
)
# Coarser distance buckets for the share tables.
DISTANCE_GROUPS: Mapping[str, str] = MappingProxyType({
    "00": "0 (adjacent)", "01": "1", "02": "2", "03": "3-5", "04": "3-5", "05": "3-5",
    **{f"{d:02d}": "6-10" for d in range(6, diag.EXACT_DISTANCES + 1)},
    "11-20": "11-50", "21-50": "11-50", diag.FAR: "51+", diag.NO_GOLD: "no gold in document",
})
DISTANCE_GROUP_ORDER = ("0 (adjacent)", "1", "2", "3-5", "6-10", "11-50", "51+", "no gold in document")
EXAMPLE_COLUMNS = ["benchmark", "line", "threshold", "min_p", "run_shape", "cause", "text", "context"]


@dataclass(frozen=True)
class Frames:
    manifest: Mapping[str, object]
    documents: pd.DataFrame
    runs: pd.DataFrame
    tokens: pd.DataFrame
    spans: pd.DataFrame
    distance: pd.DataFrame
    annotations: pd.DataFrame
    gate_offsets: Mapping[str, object] | None


def load(folder: Path) -> Frames:
    """Every frame of one diagnosis run (`runs` holds false-positive and absorbed runs; `counted` tells them apart)."""
    def read(name: str) -> pd.DataFrame:
        return pd.read_parquet(folder / f"{name}.parquet")

    offsets = folder / "gate_offsets.json"
    return Frames(json.loads((folder / "manifest.json").read_text()), read("documents"), read("fp_runs"),
                  read("fp_tokens"), read("gold_spans"), read("distance"), read("annotations"),
                  json.loads(offsets.read_text()) if offsets.exists() else None)


def name(benchmark: str) -> str:
    return BENCHMARK_NAMES.get(benchmark, benchmark)


def with_pool(frame: pd.DataFrame, by: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
    """Sums of `columns` per `by` plus the complete-gold pool (benchmark = `POOLED`), benchmarks by display name."""
    per = frame.groupby(list(by), as_index=False)[list(columns)].sum()
    rest = [key for key in by if key != "benchmark"]
    pooled = (frame.groupby(rest, as_index=False)[list(columns)].sum() if rest
              else frame[list(columns)].sum().to_frame().T)
    pooled.insert(0, "benchmark", POOLED)
    per["benchmark"] = per["benchmark"].map(name)
    return pd.concat([per, pooled], ignore_index=True)


def add_precision(frame: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    frame = frame.copy()
    for level in ("span", "token"):
        tp, fp = frame[f"{prefix}{level}_tp"], frame[f"{prefix}{level}_fp"]
        frame[f"{prefix}{level}_p"] = tp / (tp + fp)
    return frame


def overview(documents: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark and threshold: precision, false positives per 1k documents, FP tokens per FP run, and how
    concentrated the false positives are (documents without gold, the worst 1 % / 10 % of documents)."""
    counted = runs[runs.counted]
    frame = add_precision(with_pool(documents.assign(documents=1), ["benchmark", "threshold"], ["documents", *COUNTS]))
    frame["fp_tokens_per_run"] = frame.token_fp / frame.span_fp
    frame["span_fp_per_1k_docs"] = 1000 * frame.span_fp / frame.documents
    no_gold = with_pool(counted.assign(no_gold=~counted.has_gold, runs=1), ["benchmark", "threshold"],
                        ["no_gold", "runs"])
    frame = frame.merge(no_gold.assign(no_gold_share=no_gold.no_gold / no_gold.runs)[
        ["benchmark", "threshold", "no_gold_share"]], on=["benchmark", "threshold"], how="left")
    shares = []
    groups = [*documents.groupby(["benchmark", "threshold"])]
    groups += [((POOLED, t), group) for t, group in documents.groupby("threshold")]
    for (benchmark, threshold), group in groups:
        ranked = np.sort(group.span_fp.to_numpy())[::-1]
        total = ranked.sum()
        shares.append(dict(benchmark=name(benchmark), threshold=threshold,
                           top1_doc_share=ranked[: max(1, len(ranked) // 100)].sum() / total if total else np.nan,
                           top10_doc_share=ranked[: max(1, len(ranked) // 10)].sum() / total if total else np.nan))
    return frame.merge(pd.DataFrame(shares), on=["benchmark", "threshold"], how="left")


def shapes(runs: pd.DataFrame) -> pd.Series:
    single = runs.n_clean_tokens.eq(1)
    return pd.Series(np.select([single & runs.position.eq(diag.WHOLE), single], [WHOLE_WORD, WORD_PART], MULTI_WORD),
                     index=runs.index, name="run_shape")


def lookup_key(key: str) -> bool:
    """Whether a word is specific enough to join on: three letters, or two in a caseless script (``张伟``). Initials
    and two-letter codes (``a``, ``it``, ``de``) match some annotation in every benchmark."""
    letters = [char for char in key if char.isalpha()]
    caseless = all(char.lower() == char.upper() for char in letters)
    return len(letters) >= (2 if caseless else 3)


def annotated_elsewhere(runs: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Per run: whether its word (else its own text) is annotated in the same benchmark as scored gold, or only out of
    scope / retired, and the most frequent such label. The dictionary holds every annotation of the benchmark, so the
    run's own document is included. Digit-only runs and short words (`lookup_key`) are not looked up: they match
    too much."""
    frame = annotations.assign(is_gold=annotations.status.eq(diag.GOLD))
    any_gold = frame.groupby(["benchmark", "key"]).is_gold.any()
    top = frame.sort_values("n", ascending=False).drop_duplicates(["benchmark", "key", "is_gold"])
    gold_label = top[top.is_gold].set_index(["benchmark", "key"]).label
    other_label = top[~top.is_gold].set_index(["benchmark", "key"]).label
    lookup = (runs.content.ne(diag.DIGITS) & runs.word_key.map(lookup_key) & runs.run_key.map(lookup_key)).to_numpy()
    gold = np.zeros(len(runs), dtype=bool)
    other = np.zeros(len(runs), dtype=bool)
    label = np.full(len(runs), None, dtype=object)
    for column in ("word_key", "run_key"):
        keys = pd.MultiIndex.from_arrays([runs.benchmark, runs[column]])
        found = any_gold.reindex(keys).to_numpy(dtype=object)
        open_ = lookup & ~gold & ~other
        # An object array: True / False for keys in the dictionary, NaN for the others.
        is_gold = open_ & (found == True)
        is_other = open_ & (found == False)
        label[is_gold] = gold_label.reindex(keys).to_numpy(dtype=object)[is_gold]
        label[is_other] = other_label.reindex(keys).to_numpy(dtype=object)[is_other]
        gold |= is_gold
        other |= is_other
    return pd.DataFrame(dict(elsewhere_gold=gold, elsewhere_other=other, elsewhere_label=label), index=runs.index)


def causes(runs: pd.DataFrame, annotations: pd.DataFrame) -> pd.Series:
    """The first cause of `CAUSES` that applies to each run."""
    elsewhere = annotated_elsewhere(runs, annotations)
    gold_break = runs.left_break.isin(diag.GOLD_BREAKS) | runs.right_break.isin(diag.GOLD_BREAKS)
    scope_break = runs.left_break.isin(diag.IGNORED_BREAKS) | runs.right_break.isin(diag.IGNORED_BREAKS)
    conditions = [
        runs.raw_trim.notna(),
        gold_break,
        scope_break,
        runs.gender_word | runs.age_expression,
        runs.field_label | (runs.bracket.isin(MARKUP_BRACKETS) & runs.content.ne(diag.DIGITS)),
        runs.content.eq(diag.DIGITS),
        elsewhere.elsewhere_gold,
        elsewhere.elsewhere_other,
    ]
    return pd.Series(pd.Categorical(np.select(conditions, CAUSES[:-1], OTHER), categories=CAUSES),
                     index=runs.index, name="cause")


def share_table(frame: pd.DataFrame, column: str, order: Sequence[str]) -> pd.DataFrame:
    """Share of `frame`'s rows per value of `column` (columns, in `order`) for each benchmark and the pool."""
    counts = pd.crosstab(frame.benchmark.map(name), frame[column])
    counts.loc[POOLED] = counts.sum()
    counts = counts.reindex(columns=[c for c in order if c in counts.columns], fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.insert(0, "runs", counts.sum(axis=1))
    return shares


def removal_gains(documents: pd.DataFrame, runs: pd.DataFrame, tokens: pd.DataFrame, labels: pd.Series,
                  threshold: float) -> pd.DataFrame:
    """Span and token precision at `threshold` with one class of false positives taken out at a time.

    A span false positive goes with its run. A token false positive goes only when every run touching it is in the
    removed class, so a word split into fragments of two classes stays wrong.
    """
    docs = documents[documents.threshold.eq(threshold)]
    counted = runs[runs.counted & runs.threshold.eq(threshold)].assign(label=labels)
    exploded = tokens[tokens.threshold.eq(threshold)].explode("counted_runs").rename(columns={"counted_runs": "run"})
    exploded = exploded.dropna(subset=["run"]).astype({"run": int})
    exploded = exploded.merge(counted[RUN_KEYS + ["label"]], on=RUN_KEYS, how="left")
    base = with_pool(docs, ["benchmark"], COUNTS).set_index("benchmark")
    rows = []
    for label in [c for c in labels.cat.categories if c in set(counted.label)]:
        span_removed = with_pool(counted.assign(n=counted.label.eq(label)), ["benchmark"], ["n"]).set_index("benchmark").n
        per_token = exploded.assign(hit=exploded.label.eq(label)).groupby(["benchmark", "line", "token"]).hit.all()
        token_removed = with_pool(per_token.rename("n").reset_index(), ["benchmark"], ["n"]).set_index("benchmark").n
        for benchmark, row in base.iterrows():
            span_fp = row.span_fp - span_removed.get(benchmark, 0)
            token_fp = row.token_fp - token_removed.get(benchmark, 0)
            rows.append(dict(benchmark=benchmark, removed=label,
                             span_fp_removed=int(span_removed.get(benchmark, 0)),
                             token_fp_removed=int(token_removed.get(benchmark, 0)),
                             span_p=row.span_tp / (row.span_tp + span_fp),
                             token_p=row.token_tp / (row.token_tp + token_fp)))
    gains = pd.DataFrame(rows)
    actual = add_precision(base.reset_index())
    gains = gains.merge(actual[["benchmark", "span_p", "token_p"]].rename(columns=lambda c: c.replace("_p", "_p_actual")),
                        on="benchmark")
    gains["span_gain"] = gains.span_p - gains.span_p_actual
    gains["token_gain"] = gains.token_p - gains.token_p_actual
    return gains


def counterfactuals(documents: pd.DataFrame) -> pd.DataFrame:
    """Precision as scored, with the annotations' raw borders, and with the selection widened to whole words."""
    columns = [*COUNTS, *(f"raw_{c}" for c in COUNTS), *(f"widened_{c}" for c in COUNTS)]
    frame = with_pool(documents, ["benchmark", "threshold"], columns)
    for prefix in ("", "raw_", "widened_"):
        frame = add_precision(frame, prefix)
    return frame[["benchmark", "threshold", "span_p", "raw_span_p", "widened_span_p", "token_p", "raw_token_p",
                  "widened_token_p", "span_fp", "raw_span_fp", "widened_span_fp"]]


def selection_by_distance(distance: pd.DataFrame, thresholds: Sequence[float]) -> pd.DataFrame:
    """Per benchmark and token distance to gold: clean tokens, the share selected at each threshold, mean P(copy).

    The P(copy) of a bin is its lower edge plus half its width (unstored tokens read 1.0)."""
    edges = list(diag.P_EDGES)
    widths = {low: (high - low) for low, high in zip(edges, [*edges[1:], 1.0])}
    frame = distance.assign(centre=distance.p_bin + distance.p_bin.map(widths) / 2)
    rows = []
    pooled = frame.assign(benchmark=POOLED)
    for (benchmark, bucket), group in pd.concat([frame.assign(benchmark=frame.benchmark.map(name)), pooled]).groupby(
            ["benchmark", "bucket"]):
        total = group.n.sum()
        for threshold in thresholds:
            rows.append(dict(benchmark=benchmark, bucket=bucket, threshold=threshold, tokens=total,
                             selected_share=group.n[group.p_bin < threshold].sum() / total,
                             mean_p_copy=(group.n * group.centre).sum() / total))
    curves = pd.DataFrame(rows)
    curves["bucket"] = pd.Categorical(curves.bucket, categories=[b for b in DISTANCE_ORDER if b in set(curves.bucket)],
                                      ordered=True)
    return curves.sort_values(["benchmark", "threshold", "bucket"])


def plot_selection_by_distance(curves: pd.DataFrame) -> plt.Figure:
    """Top row: share of clean tokens selected by token distance to gold, one line per threshold. Bottom row: the
    gate's mean P(copy) at that distance. One column per benchmark; the no-gold bucket is left out of the lines."""
    benchmarks = [b for b in [*BENCHMARK_NAMES.values(), POOLED] if b in set(curves.benchmark)]
    thresholds = sorted(curves.threshold.unique())
    palette = dict(zip(thresholds, sns.color_palette("Blues", len(thresholds) + 1)[1:]))
    figure, axes = plt.subplots(2, len(benchmarks), figsize=(3.2 * len(benchmarks), 5.6), sharex=True, sharey="row",
                                squeeze=False, layout="constrained")
    shown = curves[curves.bucket.ne(diag.NO_GOLD)].copy()
    shown["bucket"] = shown.bucket.astype(str)
    order = [b for b in DISTANCE_ORDER if b != diag.NO_GOLD and b in set(shown.bucket)]
    for column, benchmark in enumerate(benchmarks):
        part = shown[shown.benchmark.eq(benchmark)]
        top, bottom = axes[0, column], axes[1, column]
        for threshold in thresholds:
            line = part[part.threshold.eq(threshold)].set_index("bucket").reindex(order)
            top.plot(range(len(order)), line.selected_share, marker="o", markersize=3, color=palette[threshold],
                     label=f"copy thr {threshold:g}")
        mean = part[part.threshold.eq(thresholds[0])].set_index("bucket").reindex(order)
        bottom.plot(range(len(order)), mean.mean_p_copy, marker="o", markersize=3, color="#555555")
        top.set_title(benchmark)
        bottom.set_xticks(range(len(order)), [b.lstrip("0") or "0" for b in order], rotation=90)
    axes[0, 0].set_ylabel("share selected")
    axes[1, 0].set_ylabel("mean P(copy)")
    axes[0, -1].legend(loc="upper right")
    figure.supxlabel("lexical tokens between a clean token and the nearest gold token")
    return figure


def plot_copy_probability(runs: pd.DataFrame, spans: pd.DataFrame, threshold: float) -> plt.Figure:
    """Lowest P(copy) over each false-positive run vs over each selected gold span, at `threshold`; log-scaled counts."""
    counted = runs[runs.counted & runs.threshold.eq(threshold)]
    selected = spans[spans.selected & spans.threshold.eq(threshold)]
    frame = pd.concat([counted.assign(unit="false-positive run")[["benchmark", "unit", "min_p"]],
                       selected.assign(unit="selected gold span")[["benchmark", "unit", "min_p"]]])
    frame["benchmark"] = frame.benchmark.map(name)
    benchmarks = [b for b in BENCHMARK_NAMES.values() if b in set(frame.benchmark)]
    figure, axes = plt.subplots(1, len(benchmarks), figsize=(3.4 * len(benchmarks), 3.0), sharey=True, squeeze=False,
                                layout="constrained")
    bins = np.linspace(0, threshold, 39)
    for ax, benchmark in zip(axes[0], benchmarks):
        sns.histplot(frame[frame.benchmark.eq(benchmark)], x="min_p", hue="unit", bins=bins, element="step",
                     fill=False, ax=ax, hue_order=["selected gold span", "false-positive run"],
                     palette=["#0072B2", "#E69F00"], legend=ax is axes[0][-1])
        ax.set_yscale("log")
        ax.set_title(benchmark)
        ax.set_xlabel("")
    axes[0][0].set_ylabel("units")
    figure.supxlabel(f"lowest P(copy) over the unit (every unit is selected, so below {threshold:g})")
    return figure


def border_table(spans: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per gold label at `threshold`: spans, share selected, and among selected spans the share spilling into a clean
    word on the left / right, plus how often the part `gold_anchor` cut off on that side is selected."""
    frame = spans[spans.threshold.eq(threshold)].assign(
        has_left_trim=lambda f: f.trimmed_left.str.strip().str.len().gt(0),
        has_right_trim=lambda f: f.trimmed_right.str.strip().str.len().gt(0))
    rows = []
    groups = [*frame.groupby(["benchmark", "label"])]
    groups += [((POOLED, label), group) for label, group in frame.groupby("label")]
    for (benchmark, label), group in groups:
        chosen = group[group.selected]
        left, right = group[group.has_left_trim], group[group.has_right_trim]
        rows.append(dict(
            benchmark=name(benchmark), label=label, spans=len(group), selected=group.selected.mean(),
            left_spill=chosen.left_spill.mean() if len(chosen) else np.nan,
            right_spill=chosen.right_spill.mean() if len(chosen) else np.nan,
            left_shift=chosen.left_shift.mean() if len(chosen) else np.nan,
            right_shift=chosen.right_shift.mean() if len(chosen) else np.nan,
            left_trimmed=len(left), left_trimmed_selected=left.trimmed_left_selected.mean() if len(left) else np.nan,
            right_trimmed=len(right),
            right_trimmed_selected=right.trimmed_right_selected.mean() if len(right) else np.nan))
    return pd.DataFrame(rows)


def top_strings(frame: pd.DataFrame, column: str, k: int) -> pd.DataFrame:
    """The `k` most frequent values of `column` per benchmark, as ``value (count)`` cells."""
    cells = {}
    for benchmark, group in frame.groupby("benchmark"):
        counts = group[column].value_counts().head(k)
        cells[name(benchmark)] = [f"{value} ({count})" for value, count in counts.items()]
    width = max((len(v) for v in cells.values()), default=0)
    return pd.DataFrame({b: v + [""] * (width - len(v)) for b, v in cells.items()})


def examples(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """A deterministic spread of `k` rows: the smallest hashes of (benchmark, line, start)."""
    digest = frame.apply(lambda row: hashlib.md5(f"{row.benchmark}:{row.line}:{row.start}".encode()).hexdigest(), axis=1)
    return frame.assign(_order=digest).sort_values("_order").head(k).drop(columns="_order")
