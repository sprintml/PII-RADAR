"""PII-RADAR's source gate re-read over a grid of copy thresholds and scored like the masking tables.

PII-RADAR stores P(copy) for every source token it considered editing (`radar_copy_probabilities`), and the masking tables
count a token as selected when its P(copy) lies below one copy threshold. Re-reading the stored gate at another
threshold re-scores the same run without decoding it again. The tokens selected at a higher threshold are a superset of
those selected at a lower one, so recall never falls as the threshold rises; precision usually does.

Every (file, threshold) pair is one `selection.evaluate_file` call under the mask-coverage policy with its own cache,
and each threshold's runs are pooled per benchmark by `replacement.full_population`, as in the tables (on the tables'
shared population when one is passed). The frame holds
micro precision, recall (strict or overlap, the tables' `COVERAGE_MODE`) and F1 per (threshold, benchmark, level), plus
the tables' complete-gold micro average as the extra benchmark `POOLED_BENCHMARK`; `check_against` confirms that the
slice at the tables' own threshold reproduces their cells.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..common.latex import latex_table
from ..common.paths import split_scrubbed_stem
from ..common.plot_utils import FANCY_NAMES, FIGURE_SIZE_TWOCOL_IN, REFERENCE_LINE_STYLE
from . import mask_coverage, population_cache, selection
from .copy_thresholds import check_threshold
from .registry import SINGLE_PERSON_BENCHMARKS

COPY_THRESHOLD_GRID: Final = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SELECTION_MODE: Final = "selection"
SCORING_POLICY: Final = "mask_coverage"
# The tables' last column group, carried in the frame as one more benchmark.
POOLED_BENCHMARK: Final = "complete_gold"
METRICS: Final = ("precision", "recall", "f1")
METRIC_NAMES: Final = MappingProxyType(
    {"precision": "Precision", "recall": "Recall", "f1": "F1"}
)
INCOMPLETE_GOLD_METRICS: Final = frozenset({"precision", "f1"})
# The coverage count that makes a gold unit a recall hit under each strictness of `mask_coverage.MODES`.
COVERED_BY_STRICTNESS: Final = MappingProxyType(
    {"strict": "full", "relaxed": "overlap"}
)
FRAME_COLUMNS: Final = (
    "scrubber",
    "benchmark",
    "head",
    "copy_threshold",
    "level",
    "mode",
    "precision",
    "recall",
    "f1",
    "gold",
    "covered",
    "hits",
    "false_positives",
    "documents",
    "scored_documents",
    "scored_gold_documents",
    "no_gold_documents",
    "incomplete_gold",
    "kind_scope",
)
BENCHMARK_INDEX: Final = ("Benchmark", "Metric")
THRESHOLD_HEAD: Final = "Copy threshold"
TABLE_TOLERANCE: Final = 1e-12

# Okabe-Ito blue, orange and green (all in `COLORS_LIST`), validated for colour-vision-deficiency separation on white.
# The orange is low-contrast there, so every metric also carries its own marker.
METRIC_STYLES: Final = MappingProxyType(
    {
        "precision": MappingProxyType({"color": "#0072B2", "marker": "o"}),
        "recall": MappingProxyType({"color": "#E69F00", "marker": "s"}),
        "f1": MappingProxyType({"color": "#009E73", "marker": "^"}),
    }
)
# A ring in the surface colour keeps a marker legible where it sits on another line.
MARKER_RING: Final = MappingProxyType(
    {"markeredgecolor": "white", "markeredgewidth": 0.6}
)
FIGURE_HEIGHT_IN: Final = 2.5
# Larger than the paper rcParams (8 pt labels, 7 pt ticks): these panels are read as a sweep, not a column of text.
LABEL_FONT_PT: Final = 12.0
TICK_FONT_PT: Final = 11.0
LEGEND_FONT_PT: Final = 11.0
# Each figure is zoomed on its own curves: the y axis starts at this step below its lowest score (less a margin, so no
# marker sits on the axis), and ends just above 1 by a share of its span, so a marker at a perfect score is not clipped.
Y_STEP: Final = 0.1
Y_MARGIN: Final = 0.02
Y_HEADROOM: Final = 0.03
FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300


def evaluate_grid(
    paths: Sequence[Path],
    thresholds: Sequence[float] = COPY_THRESHOLD_GRID,
    *,
    workers: int = 4,
    **kwargs: object,
) -> dict[float, list[dict]]:

    ungated = sorted(
        str(path)
        for path in paths
        if not selection.uses_copy_gate(split_scrubbed_stem(path)[1])
    )
    if ungated:
        raise ValueError(f"The copy threshold does not apply to {ungated}")
    if not paths or not thresholds:
        raise ValueError("Nothing to sweep: no files or no thresholds")
    grid = tuple(dict.fromkeys(check_threshold(threshold) for threshold in thresholds))
    started = perf_counter()
    results: dict[float, list[dict]] = {threshold: [] for threshold in grid}
    errors: list[tuple[str, float, str]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(
                selection.evaluate_file,
                path,
                copy_threshold=threshold,
                mode=SELECTION_MODE,
                scoring_policy=SCORING_POLICY,
                **kwargs,
            ): (path, threshold)
            for threshold in grid
            for path in sorted(paths)
        }
        for done, job in enumerate(as_completed(jobs), 1):
            path, threshold = jobs[job]
            try:
                result = job.result()
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                errors.append((str(path), threshold, repr(error)))
                print(f"FAILED {path} @ {threshold:g}: {error!r}", flush=True)
                continue
            results[threshold].append(result)
            print(
                f"{done}/{len(jobs)} {path} @ {threshold:g}: {result['records']}",
                flush=True,
            )
    if errors:
        raise RuntimeError(f"Copy-threshold evaluation failed: {errors}")
    print(
        f"Evaluated or loaded {len(jobs)} (file, threshold) pairs in {perf_counter() - started:.1f}s "
        f"with {workers} workers.",
        flush=True,
    )
    return {
        threshold: sorted(runs, key=lambda run: (run["benchmark"], run["scrubber"]))
        for threshold, runs in results.items()
    }


def _strictness(mode: str) -> str:
    if mode not in mask_coverage.MODES:
        raise ValueError(
            f"mode must be one of {sorted(mask_coverage.MODES)}, got {mode!r}"
        )
    return mask_coverage.MODES[mode]


def _head(benchmark: str) -> str:
    if benchmark == POOLED_BENCHMARK:
        return mask_coverage.POOLED_HEAD
    return mask_coverage.BENCHMARK_HEADS.get(benchmark, benchmark)


def _benchmark_order(frame: pd.DataFrame) -> list[str]:
    """The tables' order: benchmarks by key, the pooled row last."""
    benchmarks = set(frame.benchmark)
    return sorted(benchmarks - {POOLED_BENCHMARK}) + (
        [POOLED_BENCHMARK] if POOLED_BENCHMARK in benchmarks else []
    )


def _level_scores(
    subset: pd.DataFrame, level: str, strictness: str
) -> dict[str, float | int]:
    """Micro scores of one level from the summed counts of `full_population` rows."""
    hits, false_positives = int(subset[f"{level}_tp"].sum()), int(
        subset[f"{level}_fp"].sum()
    )
    covered = int(subset[f"{level}_{COVERED_BY_STRICTNESS[strictness]}"].sum())
    gold = int(subset[f"gold_{level}"].sum())
    precision = hits / (hits + false_positives) if hits + false_positives else math.nan
    recall = covered / gold if gold else math.nan
    return dict(
        precision=precision,
        recall=recall,
        f1=mask_coverage.f1(precision, recall),
        gold=gold,
        covered=covered,
        hits=hits,
        false_positives=false_positives,
    )


def blank_incomplete_gold(frame: pd.DataFrame) -> pd.DataFrame:
    """`INCOMPLETE_GOLD_METRICS` dropped wherever the gold is incomplete, leaving recall.

    SPY and Privasis annotate one person per document, so the PII their gold never names is scored as a false
    positive: precision and F1 there measure the annotation, not the system, and reporting them invites a
    comparison that means nothing. Recall survives -- a gold span that exists is still either covered or not --
    which is why only the two metrics are dropped and not the benchmarks.

    The counts stay untouched, so `check_against` still reproduces the masking tables and `POOLED_BENCHMARK`,
    which already sums the complete-gold benchmarks alone, is unaffected.
    """
    incomplete = frame.incomplete_gold.to_numpy(dtype=bool)
    return frame.assign(
        **{
            metric: frame[metric].mask(incomplete)
            for metric in sorted(INCOMPLETE_GOLD_METRICS)
        }
    )


def sweep_frame(
    results_by_threshold: Mapping[float, Sequence[Mapping]],
    system: str,
    *,
    mode: str = "strict",
    scope_policy: str = "per_scrubber",
    population: Mapping[str, frozenset] | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Micro precision, recall and F1 of `system` per (copy threshold, benchmark, level), one row each.

    Each threshold's runs are pooled like the masking tables (`replacement.full_population`, per-run cached by
    `population_cache`, with the same `scope_policy` and, when the tables score a shared `population`, the same
    documents), so a benchmark row at the tables' threshold is their cell. The `POOLED_BENCHMARK` rows sum the counts of the complete-gold benchmarks
    before taking the rates, as the tables' last column group does.
    """
    strictness = _strictness(mode)
    rows = []
    for threshold in sorted(results_by_threshold):
        runs = [
            run for run in results_by_threshold[threshold] if run["scrubber"] == system
        ]
        if not runs:
            raise ValueError(f"No {system} runs at copy threshold {threshold:g}")
        read_at = {run["header"].get("copy_threshold") for run in runs}
        if read_at != {threshold}:
            raise ValueError(
                f"Runs filed under copy threshold {threshold:g} read the gate at "
                f"{sorted(read_at, key=str)}"
            )
        frame, _ = population_cache.full_population(
            runs, [system], scope_policy=scope_policy, population=population, workers=workers
        )
        kind_scope = mask_coverage.scope_note(frame)
        benchmarks = sorted(frame.benchmark)
        complete = [
            benchmark
            for benchmark in benchmarks
            if benchmark not in SINGLE_PERSON_BENCHMARKS
        ]
        groups = [
            (benchmark, frame[frame.benchmark.eq(benchmark)])
            for benchmark in benchmarks
        ]
        if complete:
            groups.append((POOLED_BENCHMARK, frame[frame.benchmark.isin(complete)]))
        for benchmark, subset in groups:
            base = dict(
                scrubber=system,
                benchmark=benchmark,
                head=_head(benchmark),
                copy_threshold=threshold,
                mode=mode,
                documents=int(subset.documents.sum()),
                scored_documents=int(subset.scored_documents.sum()),
                scored_gold_documents=int(subset.scored_gold_documents.sum()),
                no_gold_documents=int(subset.no_gold_documents.sum()),
                incomplete_gold=bool(subset.incomplete_gold.any()),
                kind_scope=kind_scope,
            )
            rows.extend(
                dict(base, level=level, **_level_scores(subset, level, strictness))
                for level in mask_coverage.LEVELS
            )
    return pd.DataFrame(rows, columns=list(FRAME_COLUMNS))


def _same(left: float, right: float) -> bool:
    return (math.isnan(left) and math.isnan(right)) or math.isclose(
        left, right, rel_tol=0, abs_tol=TABLE_TOLERANCE
    )


def check_against(
    frame: pd.DataFrame,
    table_frame: pd.DataFrame,
    *,
    copy_threshold: float,
    mode: str = "strict",
) -> None:
    """Raise unless the sweep at `copy_threshold` reproduces the swept system's per-benchmark table cells.

    `table_frame` is the `full_population` frame the masking tables are built from; only the swept system is read.
    """
    _strictness(mode)
    swept = frame[
        frame.copy_threshold.eq(copy_threshold) & frame.benchmark.ne(POOLED_BENCHMARK)
    ]
    if swept.empty:
        raise ValueError(f"No sweep rows at copy threshold {copy_threshold:g}")
    scored = mask_coverage.with_mode_scores(
        table_frame[table_frame.scrubber.isin(set(swept.scrubber))], mode
    )
    table = scored.set_index(["scrubber", "benchmark"])
    if set(table.index) != set(zip(swept.scrubber, swept.benchmark)):
        raise ValueError(
            f"The sweep covers {sorted(set(zip(swept.scrubber, swept.benchmark)))}, "
            f"the tables {sorted(table.index)}"
        )
    mismatches = []
    for row in swept.itertuples():
        for metric in METRICS:
            expected = table.at[
                (row.scrubber, row.benchmark), f"{row.level}_{metric}_micro"
            ]
            if not _same(getattr(row, metric), expected):
                mismatches.append(
                    (row.benchmark, row.level, metric, getattr(row, metric), expected)
                )
    if mismatches:
        raise ValueError(
            f"The sweep at copy threshold {copy_threshold:g} does not reproduce the masking tables: "
            f"{mismatches[:6]}"
        )


def _check_single(frame: pd.DataFrame) -> None:
    for column in ("scrubber", "mode", "kind_scope"):
        if frame[column].nunique() != 1:
            raise ValueError(
                f"The sweep frame mixes {column} values: {sorted(frame[column].unique())}"
            )


def pivot(frame: pd.DataFrame, level: str) -> pd.DataFrame:
    """One level as a numeric (benchmark, metric) x copy-threshold frame, benchmarks in table order."""
    subset = blank_incomplete_gold(frame)
    subset = subset[subset.level.eq(level)]
    if subset.empty:
        raise ValueError(f"No sweep rows at level {level!r}")
    values = subset.melt(
        id_vars=["benchmark", "copy_threshold"],
        value_vars=list(METRICS),
        var_name="metric",
    ).pivot(index=["benchmark", "metric"], columns="copy_threshold", values="value")
    order = [
        (benchmark, metric)
        for benchmark in _benchmark_order(subset)
        for metric in METRICS
    ]
    values = values.reindex(order)
    values.index = pd.MultiIndex.from_tuples(
        [(_head(benchmark), METRIC_NAMES[metric]) for benchmark, metric in order],
        names=list(BENCHMARK_INDEX),
    )
    values.columns.name = THRESHOLD_HEAD
    return values


def _caption(frame: pd.DataFrame, level: str, marked_threshold: float | None) -> str:
    system = frame.scrubber.iloc[0]
    unit = "token" if level == "token" else "span"
    marked = (
        f"; the masking tables read the gate at {marked_threshold:g}."
        if marked_threshold is not None
        else "."
    )
    parts = [
        (
            f"{FANCY_NAMES.get(system, system)} copy-threshold sweep: {mask_coverage.LEVEL_NAMES[level].lower()}-level "
            f"masking coverage (micro, per benchmark; {frame['mode'].iloc[0]} mode); verified source selections only."
        ),
        (
            "A source token is selected when its copy probability lies below the threshold, so a higher threshold "
            f"selects more tokens{marked}"
        ),
        (
            (
                f"Precision is the share of selected {unit}s overlapping gold, "
                if level == "token"
                else "Precision counts the gold spans the selection touches as hits and the runs of selected "
                "substantive characters outside gold (bridging punctuation and whitespace, never gold) that cover "
                "a clean lexical token as false positives, "
            )
            + f"recall the share of gold {unit}s covered "
            "(strict recall requires all substantive characters, overlap recall requires any), and F1 their harmonic "
            "mean."
        ),
    ]
    if POOLED_BENCHMARK in set(frame.benchmark):
        complete = [
            _head(benchmark)
            for benchmark in _benchmark_order(frame)
            if benchmark != POOLED_BENCHMARK
            and benchmark not in SINGLE_PERSON_BENCHMARKS
        ]
        parts.append(
            f"{mask_coverage.POOLED_HEAD} sums the counts of the complete-gold benchmarks "
            f"({', '.join(complete)}) before taking the rates."
        )
    if frame.incomplete_gold.any():
        parts.append(
            "SPY and Privasis annotate one person per document, so PII their gold never names scores as a false "
            "positive; their precision and F1 would measure the annotation rather than the system and are left "
            "blank. Their recall is unaffected and is reported."
        )
    parts.append(
        f"{frame.kind_scope.iloc[0]} Documents without in-scope gold contribute false positives outside gold and ignored regions. Best of a row bold, runner-up "
        "underlined; ranks use three-decimal values, including ties."
    )
    return " ".join(parts)


def tables(
    frame: pd.DataFrame, *, label: str, marked_threshold: float | None = None
) -> dict[str, str]:
    """One LaTeX float per level: a row per (benchmark, metric), a column per copy threshold.

    The best value of a row is bold and the runner-up underlined, as in the masking tables, and the precision and F1
    rows of an incomplete-gold benchmark are blank (`blank_incomplete_gold`). `label` is the prefix; the level is
    appended.
    """
    _check_single(frame)
    result = {}
    for level in mask_coverage.LEVELS:
        values = pivot(frame, level)
        rows = [
            mask_coverage._ranked_cells(list(numbers)) for numbers in values.to_numpy()
        ]
        columns = pd.MultiIndex.from_tuples(
            [(THRESHOLD_HEAD, f"{threshold:g}") for threshold in values.columns]
        )
        result[level] = "% Requires xcolor\n" + latex_table(
            pd.DataFrame(rows, index=values.index, columns=columns),
            escape_cells=False,
            caption=_caption(frame, level, marked_threshold),
            label=f"{label}-{level}",
        )
    return result


def y_limits(scores: pd.Series) -> tuple[float, float]:
    """The y range of one figure, shared by its panels: from a `Y_STEP` below the lowest score to just above 1."""
    finite = scores.dropna()
    lower = (
        max(0.0, math.floor((finite.min() - Y_MARGIN) / Y_STEP) * Y_STEP)
        if len(finite)
        else 0.0
    )
    return lower, 1.0 + Y_HEADROOM * (1.0 - lower)


def plot_benchmark(
    frame: pd.DataFrame, benchmark: str, *, marked_threshold: float | None = None
) -> Figure:
    """Precision, recall and F1 over the copy thresholds of one benchmark: the token level left, the span level right.

    Each panel is titled with its level. Both share one y range (`y_limits`), zoomed on the benchmark's scores.
    `marked_threshold` draws a dotted rule at the threshold the masking tables read.
    """
    _check_single(frame)
    subset = blank_incomplete_gold(frame)
    subset = subset[subset.benchmark.eq(benchmark)]
    if subset.empty:
        raise ValueError(f"No sweep rows for {benchmark!r}")
    thresholds = sorted(subset.copy_threshold.unique())
    limits = y_limits(subset[list(METRICS)].stack())
    figure, axes = plt.subplots(
        1,
        len(mask_coverage.LEVELS),
        sharey=True,
        figsize=(FIGURE_SIZE_TWOCOL_IN[0], FIGURE_HEIGHT_IN),
    )
    for axis, level in zip(axes, mask_coverage.LEVELS, strict=True):
        rows = subset[subset.level.eq(level)].sort_values("copy_threshold")
        for metric in METRICS:
            axis.plot(
                rows.copy_threshold,
                rows[metric],
                label=METRIC_NAMES[metric],
                **METRIC_STYLES[metric],
                **MARKER_RING,
            )
        if marked_threshold is not None:
            axis.axvline(
                marked_threshold,
                label=f"Our threshold: ({marked_threshold:g})",
                **REFERENCE_LINE_STYLE,
            )
        axis.set_xticks(thresholds, [f"{threshold:g}" for threshold in thresholds])
        axis.set_xlabel(THRESHOLD_HEAD, fontsize=LABEL_FONT_PT)
        axis.set_title(
            f"{mask_coverage.LEVEL_NAMES[level]} level", fontsize=LABEL_FONT_PT
        )
        axis.tick_params(axis="both", labelsize=TICK_FONT_PT)
        axis.set_ylim(*limits)
        axis.grid(axis="y")
    axes[0].set_ylabel("Score", fontsize=LABEL_FONT_PT)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=len(labels),
        fontsize=LEGEND_FONT_PT,
    )
    return figure


def figures(
    frame: pd.DataFrame, *, marked_threshold: float | None = None
) -> dict[str, Figure]:
    return {
        benchmark: plot_benchmark(frame, benchmark, marked_threshold=marked_threshold)
        for benchmark in _benchmark_order(frame)
    }


def write_figures(
    figures_by_benchmark: Mapping[str, Figure], out_dir: Path
) -> list[Path]:
    """Every figure as PDF and PNG under `out_dir`, named after its benchmark; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for benchmark, figure in figures_by_benchmark.items():
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{benchmark}.{fmt}"
            figure.savefig(
                path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None
            )
            paths.append(path)
    return paths
