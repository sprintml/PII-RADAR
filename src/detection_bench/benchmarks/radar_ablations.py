"""The 17 ablations against PII-RADAR, every one stopped at step 7810: tables and one set of figures per parameter.

`notebooks/benchmark_eval_ablations.ipynb` scores the `radar_abl_<variant>` tags (`scrubber_names.RADAR_ABLATION_TAGS`,
written by `bash_scripts/detection_bench/run_radar_ablations.sbatch`) under the masking-coverage policy of `benchmark_eval.ipynb` and re-reads
every gate over the copy-threshold grid (`radar_checkpoints.sweep_systems`); `notebooks/benchmark_shape_eval_ablations.ipynb`
reads the same ablations for what the decoder writes into the spans it replaces. Both run one section per recipe
parameter an ablation changes (`PARAMETERS`, `parameter_groups`): attention, backbone, profile conditioning, span
objective, frames per token, and the copy / edit loss weights as two series -- the edit weight at copy 0.1, and copy =
edit -- with copy 0.1 / edit 0.1 on both.

This module holds the tables (`summary_table`, `benchmark_table`, `delta_table`, `loss_weight_frame`) and the
per-parameter figures: `detection_figure` (precision, recall and F1 at one copy threshold, one panel each),
`tradeoff_figure` (the precision-recall paths over the copy-threshold grid) and `shares_figure` (any table of shares,
one panel per column). Each draws a parameter's ablations as bars named by their setting, colours from
`plot_utils.COLORS_LIST` in a fixed order, against PII-RADAR as lines in its own colour: the un-ablated recipe at the
same step, *PII-RADAR (step 7810)*, solid, and the paper's model trained to the end, *PII-RADAR (ours)*, dashed.
`detection_overview_figure` (precision, recall and F1) and `shares_overview_figure` draw every parameter at once,
as horizontal bars: a row per ablation named by its table label, written once at the left of each row of panels, the
parameters one group under the other (setting colours restart inside each group so they match that parameter's section;
copy 0.1 / edit 0.1 appears in both loss groups). `borrowed_profiles` lends PII-RADAR (step 7810)'s sampled identities
to the run that conditions on none, so its surrogates can be read against them as a chance level.

Every ablation stopped at step 7810 with its LR schedule kept, so it is compared with PII-RADAR's recipe at the same
step: `radar_ckpts_7810`, the recipe's rerun under seed 33243 saved every 781 steps (no un-ablated run of the ablations'
own seed was saved at step 7810). Its neighbouring checkpoints 7029 and 8591 show how far the recipe alone moves within
one save interval -- a crude noise band, not a confidence interval -- drawn as a grey band behind the bars.
"""

from __future__ import annotations

import math
import re
import textwrap
from bisect import bisect
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import cycle
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from ..common.plot_utils import (
    BASELINE_COLOR,
    COLOR_BY_SCRUBBER,
    COLORS_LIST,
    FANCY_NAMES,
    FIGURE_SIZE_TWOCOL_IN,
)
from ..common.scrubber_names import RADAR_ABLATION_PREFIX, RADAR_ABLATION_TAGS
from . import mask_coverage
from . import replaced_spans as rs
from .mask_coverage_sweep import METRIC_NAMES, METRICS, POOLED_BENCHMARK
from .radar_checkpoints import at_threshold, checkpoint_step
from .surrogate_outcomes import BAR_EDGE, BAR_WIDTH
from .validity import GOLD
from .value_ranks import GOLD_NAME

ARCHITECTURE: Final = "Architecture"
OBJECTIVE: Final = "Objective"
LOSS_WEIGHTS: Final = "Loss weights"
REFERENCE: Final = "Reference"
FAMILIES: Final = (ARCHITECTURE, OBJECTIVE, LOSS_WEIGHTS, REFERENCE)

BASELINE: Final = "radar_ckpts_7810"
RADAR: Final = "pii_radar"
NOISE_BAND: Final = ("radar_ckpts_7029", BASELINE, "radar_ckpts_8591")
REFERENCE_SYSTEMS: Final = (BASELINE, "radar_ckpts_7029", "radar_ckpts_8591", RADAR)
# PII-RADAR's two lines in every figure: the un-ablated recipe at the ablations' step, and the paper's model.
RADAR_LINES: Final = (BASELINE, RADAR)
PII_RADAR: Final = "PII-RADAR"
REFERENCE_LABELS: Final = MappingProxyType(
    {
        **{system: f"{PII_RADAR} (step {checkpoint_step(system)})" for system in NOISE_BAND},
        RADAR: FANCY_NAMES[RADAR],
        GOLD: GOLD_NAME,
    }
)
RADAR_COLOR: Final = COLOR_BY_SCRUBBER[RADAR]
# The band's other checkpoints are only a range: a band behind the bars, thin grey precision-recall paths. The Ground
# Truth is dotted in the unscrubbed red, so it never reads as PII-RADAR's dashed line.
BAND_COLOR: Final = "0.9"
BAND_PATH_COLOR: Final = "0.65"
REFERENCE_STYLES: Final = MappingProxyType(
    {
        BASELINE: {"color": RADAR_COLOR, "linestyle": "-", "linewidth": 1.5},
        "radar_ckpts_7029": {"color": BAND_PATH_COLOR, "linestyle": "-", "linewidth": 0.8},
        "radar_ckpts_8591": {"color": BAND_PATH_COLOR, "linestyle": "-", "linewidth": 0.8},
        RADAR: {"color": RADAR_COLOR, "linestyle": (0, (4, 2)), "linewidth": 1.3},
        GOLD: {"color": BASELINE_COLOR, "linestyle": ":", "linewidth": 1.5},
    }
)
# The Ground Truth is a reference of the shape views only: it is never scrubbed, so it stays out of
# REFERENCE_SYSTEMS, the system list the masking notebook evaluates.
SHAPE_REFERENCES: Final = (*REFERENCE_SYSTEMS, GOLD)
# PII-RADAR's own copy / edit loss weights. No loss ablation repeats them, so PII-RADAR (step 7810) stands in for them.
RADAR_LOSS_WEIGHTS: Final = (0.1, 2.0)
# Every variant that is not a loss ablation, with its family, the label a table names it by and the setting a figure
# names its bar by inside the parameter's section.
FAMILY_BY_VARIANT: Final = MappingProxyType(
    {
        "causal": ARCHITECTURE,
        "qwen3_4b": ARCHITECTURE,
        "unconditioned": ARCHITECTURE,
        "left_to_right_ce": OBJECTIVE,
        "frames3": OBJECTIVE,
        "frames5": OBJECTIVE,
        "frames30": OBJECTIVE,
        "frames100": OBJECTIVE,
    }
)
LABEL_BY_VARIANT: Final = MappingProxyType(
    {
        "causal": "Causal attention",
        "qwen3_4b": "Qwen3-4B backbone",
        "unconditioned": "No profile",
        "left_to_right_ce": "Left-to-right CE",
        "frames3": "3 frames per token",
        "frames5": "5 frames per token",
        "frames30": "30 frames per token",
        "frames100": "100 frames per token",
    }
)
SETTING_BY_VARIANT: Final = MappingProxyType(
    {
        "causal": "causal",
        "qwen3_4b": "Qwen3-4B",
        "unconditioned": "off",
        "left_to_right_ce": "left-to-right CE",
        "frames3": "3",
        "frames5": "5",
        "frames30": "30",
        "frames100": "100",
    }
)
# `loss_copy0p1_edit0p5`: `p` stands for the decimal point, which a tag cannot hold.
LOSS_VARIANT_RE: Final = re.compile(r"loss_copy(?P<copy>\d+(?:p\d+)?)_edit(?P<edit>\d+(?:p\d+)?)")
COPY_FIXED_SERIES: Final = f"copy {RADAR_LOSS_WEIGHTS[0]:g}"
COPY_EQUALS_EDIT_SERIES: Final = "copy = edit"
SERIES_ORDER: Final = (COPY_FIXED_SERIES, COPY_EQUALS_EDIT_SERIES)
# The recipe parameter each ablation changes, in section order, with PII-RADAR's own setting of it. The loss ablations
# split into the two series of `loss_weight_frame`, so copy 0.1 / edit 0.1 is in both.
ATTENTION: Final = "Attention"
BACKBONE: Final = "Backbone"
PROFILE: Final = "Profile conditioning"
SPAN_OBJECTIVE: Final = "Span objective"
FRAMES: Final = "Frames per token"
EDIT_WEIGHT: Final = f"Edit loss weight (copy {RADAR_LOSS_WEIGHTS[0]:g})"
EQUAL_WEIGHTS: Final = "Copy = edit loss weight"
PARAMETERS: Final = (ATTENTION, BACKBONE, PROFILE, SPAN_OBJECTIVE, FRAMES, EDIT_WEIGHT, EQUAL_WEIGHTS)
PARAMETER_BY_VARIANT: Final = MappingProxyType(
    {
        "causal": ATTENTION,
        "qwen3_4b": BACKBONE,
        "unconditioned": PROFILE,
        "left_to_right_ce": SPAN_OBJECTIVE,
        "frames3": FRAMES,
        "frames5": FRAMES,
        "frames30": FRAMES,
        "frames100": FRAMES,
    }
)
RADAR_SETTING_BY_PARAMETER: Final = MappingProxyType(
    {
        ATTENTION: "bidirectional",
        BACKBONE: "Qwen3-0.6B",
        PROFILE: "on",
        SPAN_OBJECTIVE: "CTC",
        FRAMES: "10",
        EDIT_WEIGHT: f"{RADAR_LOSS_WEIGHTS[1]:g}",
        EQUAL_WEIGHTS: f"copy {RADAR_LOSS_WEIGHTS[0]:g} / edit {RADAR_LOSS_WEIGHTS[1]:g}, not on this series",
    }
)
# What PII-RADAR does with each parameter and what its ablations change, as both notebooks open its section.
PARAMETER_DESCRIPTIONS: Final = MappingProxyType(
    {
        ATTENTION: "PII-RADAR attends in both directions over the document. The ablation masks attention causally, so "
        "each token sees only the tokens before it.",
        BACKBONE: "PII-RADAR is built on Qwen3-0.6B. The ablation trains the same recipe on Qwen3-4B, with about 6.7 "
        "times the parameters.",
        PROFILE: "PII-RADAR conditions every rewrite on a sampled target profile, the identity whose values it writes "
        "into the replaced spans. The ablation (`profile_conditioned: false`) reads the document alone.",
        SPAN_OBJECTIVE: "PII-RADAR trains each span's frames with CTC. The ablation trains them by cross-entropy, read "
        "left to right up to a PAD.",
        FRAMES: "PII-RADAR gives each source token 10 frames. The ablations give it 3, 5, 30 and 100. The 3- and "
        "5-frame runs train on data rebuilt for their frame count. The 30- and 100-frame runs train on PII-RADAR's own "
        "data, since every document that fits 10 frames also fits more.",
        EDIT_WEIGHT: "PII-RADAR weights the copy loss 0.1 and the edit loss 2. These ablations keep the copy weight at "
        "0.1 and set the edit weight to 0.1, 0.5, 5 and 10; none repeats PII-RADAR's own weights, so PII-RADAR "
        "(step 7810) stands in for edit 2.",
        EQUAL_WEIGHTS: "These ablations set the copy and edit loss weights equal, from 0.1 to 10. PII-RADAR's 0.1 / 2 "
        "is not on this series, so its lines are a reference beside it. Copy 0.1 / edit 0.1 is also in the "
        "edit-weight section.",
    }
)
# The stem every figure of a parameter's section starts with.
PARAMETER_SLUGS: Final = MappingProxyType(
    {
        ATTENTION: "attention",
        BACKBONE: "backbone",
        PROFILE: "profile",
        SPAN_OBJECTIVE: "span_objective",
        FRAMES: "frames",
        EDIT_WEIGHT: "edit_weight",
        EQUAL_WEIGHTS: "equal_weights",
    }
)
# A parameter's settings take these colours in order: `COLORS_LIST` without its pale entries (left out of
# `COLOR_BY_SCRUBBER` too) and without the pinks next to PII-RADAR's magenta, which its lines wear. Every bar also
# carries its setting as a tick label, so no colour is read alone.
SKIPPED_COLORS: Final = frozenset({"#FFD166", "#06EFB1", "#F0E442", "#CC79A7", "#AA4499"})
SETTING_COLORS: Final = tuple(color for color in COLORS_LIST if color not in SKIPPED_COLORS)
SETTING_MARKERS: Final = ("o", "s", "^", "D", "v", "P")
# A matched recall that is only a lower bound, and a run read against borrowed profiles, are hatched in white.
HATCH: Final = "//"
HATCH_COLOR: Final = "white"
MISSING_TEXT: Final = "n/a"
FIGURE_WIDTH_IN: Final = FIGURE_SIZE_TWOCOL_IN[0]
PANEL_ROW_HEIGHT_IN: Final = 1.55
TITLE_LINE_HEIGHT_IN: Final = 0.22
LEGEND_ROW_HEIGHT_IN: Final = 0.2
TRADEOFF_HEIGHT_IN: Final = 2.6
SHARE_PANEL_COLUMNS: Final = 5
# Text budgets across the two-column width at the paper's sizes (`plot_utils.setup_matplotlib`): a title line holds
# about TITLE_CHARS characters, a legend row LEGEND_CHARS label characters (each column also spends LEGEND_HANDLE_CHARS
# on its handle and gaps), a tick-label character is TICK_CHAR_IN wide and a panel-title character PANEL_TITLE_CHAR_IN.
TITLE_CHARS: Final = 85
LEGEND_CHARS: Final = 110
LEGEND_HANDLE_CHARS: Final = 6
TICK_CHAR_IN: Final = 0.055
PANEL_TITLE_CHAR_IN: Final = 0.062
# The overview figures give each ablation a row OVERVIEW_ROW_HEIGHT_IN tall, enough for its 7 pt label, and part two
# parameters by OVERVIEW_GROUP_GAP_ROWS of a row. Each row of panels also holds its titles, OVERVIEW_TITLE_LINE_IN a
# line, and under the bars its x tick labels and the layout's padding, OVERVIEW_FOOT_IN.
OVERVIEW_ROW_HEIGHT_IN: Final = 0.12
OVERVIEW_GROUP_GAP_ROWS: Final = 0.6
OVERVIEW_TITLE_LINE_IN: Final = 0.15
OVERVIEW_FOOT_IN: Final = 0.3
# Across the figure width, the row labels take their own width plus OVERVIEW_LABEL_PAD_IN (and OVERVIEW_YLABEL_IN for a
# y label beside them), and each panel OVERVIEW_PANEL_GAP_IN beside its bars. Most of that gap is OVERVIEW_WSPACE, the
# figure-width fraction constrained layout spreads over the gaps between panels: at 0.1 over four columns it keeps
# about 0.17 in between the last tick label of one panel and the first of the next, twice the layout's default pad.
OVERVIEW_LABEL_PAD_IN: Final = 0.1
OVERVIEW_YLABEL_IN: Final = 0.2
OVERVIEW_PANEL_GAP_IN: Final = 0.25
OVERVIEW_WSPACE: Final = 0.1
OVERVIEW_X_TICKS: Final = 3
# Round tick steps only (0.05, not 0.08): a narrow panel shows three or four ticks.
OVERVIEW_TICK_STEPS: Final = (1, 2, 2.5, 5, 10)
# What a y axis and its tick labels take from a panel's share of the figure width.
Y_AXIS_WIDTH_IN: Final = 0.35
# A panel of at most this many bars prints each bar's value: a lone bar near 0 (a chance level) is otherwise unread.
# A value whose bar reaches above VALUE_INSIDE_SHARE of the axis is printed inside the bar's top, in white.
VALUE_LABEL_MAX_BARS: Final = 2
VALUE_INSIDE_SHARE: Final = 0.85
VALUE_PADDING_PT: Final = 1.5
VALUE_INSIDE_PADDING_PT: Final = -8.0
# A bar panel's y axis zooms to its bars, lines and band: the lowest value sits ZOOM_FLOOR_SPANS value ranges above the
# floor (never below 0), the highest ZOOM_HEADROOM_SPANS ranges under the top (never above 1 for shares).
ZOOM_FLOOR_SPANS: Final = 0.6
ZOOM_HEADROOM_SPANS: Final = 0.3
Y_TICKS: Final = 4
# The column heads `delta_table` gives each metric.
VALUE_COLUMN: Final = "Value"
DELTA_COLUMN: Final = "Δ (pp)"
OUTSIDE_BAND_COLUMN: Final = "Outside band"


@dataclass(frozen=True)
class Ablation:
    """One `radar_abl_<variant>` tag: its family, its display label, the recipe parameters it changes (two for a loss
    ablation on both loss series) and, for a loss ablation, its two loss weights."""

    tag: str
    family: str
    label: str
    parameters: tuple[str, ...]
    copy_weight: float | None = None
    edit_weight: float | None = None

    def setting(self, parameter: str) -> str:
        """The value this ablation gives `parameter`, as a figure names its bar: the edit weight on the copy-0.1
        series, the shared weight on the copy = edit series, the variant's own setting otherwise."""
        if parameter not in self.parameters:
            raise ValueError(f"{self.tag} does not change {parameter!r}")
        if parameter == EDIT_WEIGHT:
            return f"{self.edit_weight:g}"
        if parameter == EQUAL_WEIGHTS:
            return f"{self.copy_weight:g}"
        return SETTING_BY_VARIANT[self.tag.removeprefix(RADAR_ABLATION_PREFIX)]


def loss_weights(variant: str) -> tuple[float, float] | None:
    """The (copy, edit) loss weights a `loss_copy<w>_edit<w>` variant names; None for any other variant."""
    match = LOSS_VARIANT_RE.fullmatch(variant)
    if match is None:
        return None
    return float(match["copy"].replace("p", ".")), float(match["edit"].replace("p", "."))


def ablation(tag: str) -> Ablation:
    """The family, label, parameters and loss weights of one registered ablation tag; refuses any other system."""
    if not tag.startswith(RADAR_ABLATION_PREFIX):
        raise ValueError(f"{tag!r} is no `{RADAR_ABLATION_PREFIX}<variant>` tag")
    variant = tag.removeprefix(RADAR_ABLATION_PREFIX)
    weights = loss_weights(variant)
    if weights is not None:
        copy_weight, edit_weight = weights
        on_series = ((EDIT_WEIGHT, copy_weight == RADAR_LOSS_WEIGHTS[0]), (EQUAL_WEIGHTS, copy_weight == edit_weight))
        parameters = tuple(name for name, on in on_series if on)
        if not parameters:
            raise ValueError(f"The loss ablation {tag!r} is on neither loss series; add a parameter for it")
        label = f"Copy {copy_weight:g} / edit {edit_weight:g}"
        return Ablation(tag, LOSS_WEIGHTS, label, parameters, copy_weight, edit_weight)
    if variant not in FAMILY_BY_VARIANT:
        raise ValueError(
            f"The ablation {tag!r} has no family; add {variant!r} to FAMILY_BY_VARIANT, LABEL_BY_VARIANT, "
            "SETTING_BY_VARIANT and PARAMETER_BY_VARIANT"
        )
    return Ablation(tag, FAMILY_BY_VARIANT[variant], LABEL_BY_VARIANT[variant], (PARAMETER_BY_VARIANT[variant],))


ABLATIONS: Final = tuple(ablation(tag) for tag in RADAR_ABLATION_TAGS)
ABLATION_BY_TAG: Final = MappingProxyType({entry.tag: entry for entry in ABLATIONS})


def family(system: str) -> str:
    """The family of an ablation tag; every other system is a reference."""
    entry = ABLATION_BY_TAG.get(system)
    return REFERENCE if entry is None else entry.family


def parameter_label(system: str) -> str:
    """The parameter an ablation changes, as a table names it (both loss series for copy 0.1 / edit 0.1); every other
    system is a reference."""
    entry = ABLATION_BY_TAG.get(system)
    return REFERENCE if entry is None else " / ".join(entry.parameters)


def display_name(system: str) -> str:
    """The label a table or figure shows for a system: the ablation's, the reference's, else the tag itself."""
    entry = ABLATION_BY_TAG.get(system)
    return entry.label if entry is not None else REFERENCE_LABELS.get(system, system)


def system_order(systems: Iterable[str]) -> list[str]:
    """The ablations family by family in registration order, then the references, then any other system by name."""
    present = set(systems)
    ordered = [entry.tag for name in FAMILIES for entry in ABLATIONS if entry.family == name and entry.tag in present]
    ordered += [system for system in REFERENCE_SYSTEMS if system in present]
    return ordered + sorted(present - set(ordered))


def parameter_groups(systems: Iterable[str]) -> dict[str, list[str]]:
    """The ablations among `systems` by the recipe parameter they change, in `PARAMETERS` order, each group in
    registration order -- which ascends with the setting (3 before 5 frames, loss weights upwards). A parameter that
    none of `systems` changes is left out; every system that is no ablation is ignored."""
    present = set(systems)
    groups = {
        name: [entry.tag for entry in ABLATIONS if name in entry.parameters and entry.tag in present]
        for name in PARAMETERS
    }
    return {name: members for name, members in groups.items() if members}


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` (rows keyed by a `scrubber` column) in `system_order`, with each row's parameter and display name."""
    rank = {system: index for index, system in enumerate(system_order(frame.scrubber))}
    return (
        frame.assign(parameter=frame.scrubber.map(parameter_label), system=frame.scrubber.map(display_name))
        .assign(_rank=frame.scrubber.map(rank))
        .sort_values("_rank", kind="stable")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def rename_latex(table: str, systems: Iterable[str]) -> str:
    """A LaTeX table with each labelled system's escaped tag (`radar\\_abl\\_causal`) replaced by its display name;
    a system without a label keeps its escaped tag."""
    for system in sorted(set(systems), key=len, reverse=True):
        if display_name(system) != system:
            table = table.replace(system.replace("_", r"\_"), display_name(system))
    return table


def summary_table(
    sweep: pd.DataFrame, threshold: float, *, baseline: str = BASELINE, benchmark: str = POOLED_BENCHMARK
) -> pd.DataFrame:
    """One row per system at one threshold: the parameter it changes and its label, then per level its precision,
    recall and F1 and each one's difference to `baseline` in percentage points."""
    rows = at_threshold(sweep, threshold, benchmark=benchmark)
    scores = rows.pivot(index="scrubber", columns="level", values=list(METRICS))
    if baseline not in scores.index:
        raise ValueError(f"The baseline {baseline!r} has no row at copy threshold {threshold:g}")
    columns: dict[tuple[str, str], pd.Series] = {}
    for level in mask_coverage.LEVELS:
        for metric in METRICS:
            values = scores[(metric, level)]
            columns[(mask_coverage.LEVEL_NAMES[level], METRIC_NAMES[metric])] = values
            columns[(mask_coverage.LEVEL_NAMES[level], f"Δ {METRIC_NAMES[metric]} (pp)")] = 100 * (
                values - values[baseline]
            )
    systems = system_order(scores.index)
    table = pd.DataFrame(columns).reindex(systems)
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    table.insert(0, ("", "System"), [display_name(system) for system in systems])
    table.insert(0, ("", "Parameter"), [parameter_label(system) for system in systems])
    return table.rename_axis("scrubber")


def benchmark_table(
    sweep: pd.DataFrame, threshold: float, *, metric: str = "recall", level: str = "span"
) -> pd.DataFrame:
    """`metric` per system (rows, `system_order`, display names) and benchmark (columns, the complete-gold micro
    average last) at one threshold and level."""
    rows = sweep[sweep.copy_threshold.eq(threshold) & sweep.level.eq(level)]
    if rows.empty:
        raise ValueError(f"No {level}-level sweep rows at copy threshold {threshold:g}")
    pooled_heads = sorted(rows.loc[rows.benchmark.eq(POOLED_BENCHMARK), "head"].unique())
    heads = sorted(set(rows["head"]) - set(pooled_heads)) + pooled_heads
    table = rows.pivot(index="scrubber", columns="head", values=metric)
    table = table.reindex(index=system_order(table.index), columns=heads)
    return table.set_axis([display_name(system) for system in table.index], axis=0).rename_axis("System")


def delta_table(
    frame: pd.DataFrame,
    *,
    names: Mapping[str, str] | None = None,
    baseline: str = BASELINE,
    band: Sequence[str] = NOISE_BAND,
) -> pd.DataFrame:
    """One row per system of `frame` (systems x metrics, every metric a share) in `system_order` with `GOLD` last: the
    parameter it changes and its label, then per metric (named by `names`) the value, its difference to `baseline` in
    percentage points, and whether it lies outside the band systems' range (NA for the band systems themselves and for a
    missing value). Refuses a table without the baseline row."""
    if baseline not in frame.index:
        raise ValueError(f"The baseline {baseline!r} is no row of the table")
    names = dict(names or {})
    systems = [system for system in system_order(frame.index) if system != GOLD]
    systems += [GOLD] if GOLD in frame.index else []
    columns: dict[tuple[str, str], pd.Series] = {}
    for metric in frame.columns:
        values = frame[metric].astype(float).reindex(systems)
        band_values = values.reindex(band).dropna()
        outside = [
            pd.NA if system in band or pd.isna(value) or band_values.empty
            else not band_values.min() <= value <= band_values.max()
            for system, value in values.items()
        ]
        name = names.get(metric, metric)
        columns[(name, VALUE_COLUMN)] = values
        columns[(name, DELTA_COLUMN)] = 100 * (values - values[baseline])
        columns[(name, OUTSIDE_BAND_COLUMN)] = pd.Series(outside, index=values.index, dtype="boolean")
    table = pd.DataFrame(columns, index=systems)
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    table.insert(0, ("", "System"), [display_name(system) for system in systems])
    table.insert(0, ("", "Parameter"), [parameter_label(system) for system in systems])
    return table.rename_axis("scrubber")


def borrowed_profiles(
    profiles: pd.DataFrame, spans: pd.DataFrame, *, recipient: str, donor: str = BASELINE
) -> pd.DataFrame:
    """`donor`'s rows of a `replaced_spans` profile frame relabelled as `recipient`'s, so that a run conditioned on no
    profile (`radar_abl_unconditioned`) can be read by `radar_conditioning.build(spans, <these rows>,
    scrubber=recipient, ...)` against the identity every conditioned run drew for the same document: its chance level.

    Documents match on (benchmark, record_id), the key `radar_conditioning` reads: every run reads the same input file
    unsharded, so one record id names one document in all of them. Refuses a recipient with profiles of its own, a
    donor without any, and a recipient document the donor holds under another sample id or not at all; Nemotron
    repeats sample ids, so they prove the alignment only next to the record id.
    """
    if profiles[rs.SCRUBBER].eq(recipient).any():
        raise ValueError(f"{recipient} has profile rows of its own; it needs no borrowed ones")
    lent = profiles[profiles[rs.SCRUBBER].eq(donor)].astype({rs.RECORD_ID: "int64"})
    if lent.empty:
        raise ValueError(f"{donor} has no profile rows to lend")
    key = [rs.BENCHMARK, rs.RECORD_ID]
    donor_id = f"{rs.SAMPLE_ID}_donor"
    documents = (
        spans.loc[spans[rs.SCRUBBER].eq(recipient), [*key, rs.SAMPLE_ID]]
        .drop_duplicates()
        .astype({rs.RECORD_ID: "int64"})
    )
    matched = documents.merge(
        lent[[*key, rs.SAMPLE_ID]].rename(columns={rs.SAMPLE_ID: donor_id}), on=key, how="left",
        validate="many_to_one",
    )
    misaligned = matched[
        matched[donor_id].isna() | matched[rs.SAMPLE_ID].astype(str).ne(matched[donor_id].astype(str))
    ]
    if not misaligned.empty:
        first = misaligned.iloc[0]
        raise ValueError(
            f"{len(misaligned):,} documents of {recipient} have no {donor} profile under their own sample_id, e.g. "
            f"{first[rs.BENCHMARK]} record {first[rs.RECORD_ID]}: {first[rs.SAMPLE_ID]!r} vs {first[donor_id]!r}"
        )
    return lent.assign(**{rs.SCRUBBER: recipient}).reset_index(drop=True)


def loss_weight_series(frame: pd.DataFrame) -> pd.DataFrame:
    """The loss ablations among `frame`'s rows (keyed by a `scrubber` column) with their copy and edit weights and the
    series each lies on: `COPY_FIXED_SERIES` holds the copy weight at PII-RADAR's, `COPY_EQUALS_EDIT_SERIES` sets both
    weights equal, so copy 0.1 / edit 0.1 appears once on each. Every other row is dropped; the rows run series by
    series in `SERIES_ORDER`, by edit weight within one."""
    rows = frame[frame.scrubber.map(family).eq(LOSS_WEIGHTS)]
    entries = [ABLATION_BY_TAG[system] for system in rows.scrubber]
    rows = rows.assign(
        copy_weight=[entry.copy_weight for entry in entries], edit_weight=[entry.edit_weight for entry in entries]
    )
    series = pd.concat(
        [
            rows[rows.copy_weight.eq(RADAR_LOSS_WEIGHTS[0])].assign(series=COPY_FIXED_SERIES),
            rows[rows.copy_weight.eq(rows.edit_weight)].assign(series=COPY_EQUALS_EDIT_SERIES),
        ],
        ignore_index=True,
    )
    rank = {name: index for index, name in enumerate(SERIES_ORDER)}
    return (
        series.assign(_rank=series.series.map(rank))
        .sort_values(["_rank", "edit_weight"], kind="stable")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def loss_weight_frame(sweep: pd.DataFrame, threshold: float, *, benchmark: str = POOLED_BENCHMARK) -> pd.DataFrame:
    """The loss ablations at one threshold, one row per (series, ablation, level) with both weights: series
    `COPY_FIXED_SERIES` holds the copy weight at PII-RADAR's, `COPY_EQUALS_EDIT_SERIES` sets both weights equal
    (copy 0.1 / edit 0.1 belongs to both)."""
    rows = loss_weight_series(at_threshold(sweep, threshold, benchmark=benchmark))
    if rows.empty:
        raise ValueError(f"No loss ablation rows at copy threshold {threshold:g}")
    frame = rows.sort_values(["series", "level", "edit_weight"])
    return frame[["series", "scrubber", "copy_weight", "edit_weight", "level", *METRICS]].reset_index(drop=True)


# --- Figures: one parameter's ablations as bars against PII-RADAR's lines -----------------------------------------


def _members(parameter: str, systems: Iterable[str]) -> list[str]:
    """The ablations among `systems` that change `parameter`, in order of setting; refuses a parameter none of them
    changes and one with more settings than `SETTING_COLORS`."""
    members = parameter_groups(systems).get(parameter, [])
    if not members:
        raise ValueError(f"No ablation of {parameter!r} among the systems")
    if len(members) > len(SETTING_COLORS):
        raise ValueError(f"{parameter!r} has {len(members)} settings, more than the {len(SETTING_COLORS)} colours")
    return members


def _groups(systems: Iterable[str]) -> list[tuple[str, list[str]]]:
    """Every parameter among `systems` with its members, in `PARAMETERS` order; refuses when none has an ablation and
    when any parameter has more settings than `SETTING_COLORS`."""
    groups = parameter_groups(systems)
    if not groups:
        raise ValueError("No ablation among the systems")
    for parameter, members in groups.items():
        if len(members) > len(SETTING_COLORS):
            raise ValueError(
                f"{parameter!r} has {len(members)} settings, more than the {len(SETTING_COLORS)} colours"
            )
    return list(groups.items())


def _title(parameter: str, detail: str, present: Collection[str], where: str) -> str:
    """`<parameter> (PII-RADAR: <its setting>): <detail>` -- the detail on a line of its own when both would not fit
    one -- and under it the registered ablations of the parameter that `present` lacks."""
    head = f"{parameter} ({PII_RADAR}: {RADAR_SETTING_BY_PARAMETER[parameter]})"
    if detail:
        head = f"{head}: {detail}" if len(head) + len(detail) + 2 <= TITLE_CHARS else f"{head}\n{detail}"
    missing = [entry.label for entry in ABLATIONS if parameter in entry.parameters and entry.tag not in present]
    return head + (f"\nNot in the {where}: {', '.join(missing)}" if missing else "")


def _overview_title(detail: str, present: Collection[str], where: str) -> str:
    """`All ablations: <detail>` -- the detail on a line of its own when both would not fit one -- and under it the
    registered ablations that `present` lacks."""
    head = "All ablations"
    if detail:
        head = f"{head}: {detail}" if len(head) + len(detail) + 2 <= TITLE_CHARS else f"{head}\n{detail}"
    missing = [entry.label for entry in ABLATIONS if entry.tag not in present]
    return head + (f"\nNot in the {where}: {', '.join(missing)}" if missing else "")


def _zoom_limits(values: Iterable[float]) -> tuple[float, float] | None:
    """The value-axis range that fits the drawn `values` (bars, lines and band edges), in the margins of
    `ZOOM_FLOOR_SPANS` and `ZOOM_HEADROOM_SPANS`: the bars do not start at 0, the lines carry the comparison. None when
    nothing is drawn."""
    drawn = np.array([value for value in values if not pd.isna(value)], dtype=float)
    if drawn.size == 0:
        return None
    low, high = float(drawn.min()), float(drawn.max())
    span = high - low if high > low else max(abs(high), 1e-6) * 0.1
    bottom = low - ZOOM_FLOOR_SPANS * span
    bottom = max(bottom, 0.0) if low >= 0 else bottom
    top = high + ZOOM_HEADROOM_SPANS * span
    top = min(top, 1.0) if high <= 1.0 else top
    return bottom, top


def _zoom(axis: plt.Axes, values: Iterable[float]) -> None:
    """Fit the y axis to the drawn `values` (`_zoom_limits`)."""
    limits = _zoom_limits(values)
    if limits is not None:
        axis.set_ylim(*limits)


def _tick_rotation(labels: Sequence[str], panel_width_in: float) -> int:
    """90 when the longest of `labels` is wider than its bar's slot in a panel `panel_width_in` wide, else 0."""
    slot = 0.85 * (panel_width_in - Y_AXIS_WIDTH_IN) / len(labels)
    return 90 if max(len(label) for label in labels) * TICK_CHAR_IN > slot else 0


@dataclass(frozen=True)
class _Panel:
    """What one bar panel drew, for the figure legend."""

    references: tuple[str, ...]
    band: bool
    hatched: bool
    missing: bool


def _bar_panel(
    axis: plt.Axes,
    values: pd.Series,
    members: Sequence[str],
    parameter: str,
    *,
    references: Sequence[str],
    band: Sequence[str],
    panel_width_in: float,
    hatched: Collection[str] = (),
) -> _Panel:
    """One panel: a bar per member at its setting (`SETTING_COLORS` in order), the band systems' range shaded behind
    the bars and every reference with a value a line across the panel. A member without a value gets `n/a` at the foot
    of its slot instead of a bar; `hatched` members are hatched in white; a panel of at most `VALUE_LABEL_MAX_BARS`
    bars prints their values. `values` is indexed by system."""
    values = values.astype(float)
    heights = values.reindex(members)
    positions = np.arange(len(members))
    hatch_drawn = False
    labelled = []
    for position, system, color in zip(positions, members, SETTING_COLORS):
        height = heights[system]
        if pd.isna(height):
            axis.text(position, 0.03, MISSING_TEXT, transform=axis.get_xaxis_transform(), ha="center", va="bottom",
                      color="0.35", fontsize="small")
            continue
        container = axis.bar(position, height, width=BAR_WIDTH, color=color, zorder=2, **BAR_EDGE)
        if system in hatched:
            container[0].set_hatch(HATCH)
            container[0].set_hatchcolor(HATCH_COLOR)
            hatch_drawn = True
        if len(members) <= VALUE_LABEL_MAX_BARS:
            labelled.append((container, height))
    band_values = values.reindex(band).dropna()
    if not band_values.empty:
        axis.axhspan(band_values.min(), band_values.max(), color=BAND_COLOR, linewidth=0, zorder=0)
    drawn = tuple(system for system in references if system in values.index and not pd.isna(values[system]))
    for system in drawn:
        axis.axhline(values[system], zorder=3, **REFERENCE_STYLES[system])
    _zoom(axis, [*heights, *values.reindex(list(drawn)), *band_values])
    bottom, top = axis.get_ylim()
    for container, height in labelled:
        inside = height - bottom > VALUE_INSIDE_SHARE * (top - bottom)
        axis.bar_label(container, labels=[f"{height:.3g}"], fontsize="x-small",
                       padding=VALUE_INSIDE_PADDING_PT if inside else VALUE_PADDING_PT,
                       color=HATCH_COLOR if inside else "0.25")
    # A lone bar would fill the panel; widen its slot so it keeps the width of one bar among several.
    margin = 0.5 if len(members) == 1 else 0.15
    axis.set_xlim(-0.5 - margin, len(members) - 0.5 + margin)
    labels = [ABLATION_BY_TAG[system].setting(parameter) for system in members]
    axis.set_xticks(positions, labels, rotation=_tick_rotation(labels, panel_width_in))
    axis.tick_params(axis="x", length=0)
    axis.yaxis.set_major_locator(MaxNLocator(Y_TICKS))
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.set_axisbelow(True)
    axis.yaxis.grid(True)
    return _Panel(drawn, not band_values.empty, hatch_drawn, bool(heights.isna().any()))


@dataclass(frozen=True)
class _Row:
    """One bar row of an overview panel: its position from 0 at the top, its ablation and the bar's colour."""

    position: float
    system: str
    color: str


def _overview_rows(groups: Sequence[tuple[str, Sequence[str]]]) -> list[_Row]:
    """The bar rows of an overview panel: every parameter's ablations in order of setting, one parameter under the
    other with `OVERVIEW_GROUP_GAP_ROWS` of space between two, `SETTING_COLORS` restarting with each parameter so a bar
    keeps the colour of its parameter's section."""
    rows: list[_Row] = []
    start = 0.0
    for _, members in groups:
        rows += [
            _Row(start + index, system, color) for index, (system, color) in enumerate(zip(members, SETTING_COLORS))
        ]
        start += len(members) + OVERVIEW_GROUP_GAP_ROWS
    return rows


def _overview_panel(
    axis: plt.Axes,
    values: pd.Series,
    rows: Sequence[_Row],
    *,
    references: Sequence[str],
    band: Sequence[str],
    hatched: Collection[str] = (),
) -> _Panel:
    """One overview panel: a horizontal bar per row, labelled by the ablation's table label, the band systems' range
    shaded behind the bars and every reference with a value a vertical line down the panel. A row without a value gets
    `n/a` at its left end instead of a bar; `hatched` systems are hatched in white. `values` is indexed by system."""
    values = values.astype(float)
    widths = [values.get(row.system, np.nan) for row in rows]
    hatch_drawn = False
    for row, width in zip(rows, widths):
        if pd.isna(width):
            axis.text(0.02, row.position, MISSING_TEXT, transform=axis.get_yaxis_transform(), ha="left", va="center",
                      color="0.35", fontsize="x-small")
            continue
        container = axis.barh(row.position, width, height=BAR_WIDTH, color=row.color, zorder=2, **BAR_EDGE)
        if row.system in hatched:
            container[0].set_hatch(HATCH)
            container[0].set_hatchcolor(HATCH_COLOR)
            hatch_drawn = True
    band_values = values.reindex(band).dropna()
    if not band_values.empty:
        axis.axvspan(band_values.min(), band_values.max(), color=BAND_COLOR, linewidth=0, zorder=0)
    drawn = tuple(system for system in references if system in values.index and not pd.isna(values[system]))
    for system in drawn:
        axis.axvline(values[system], zorder=3, **REFERENCE_STYLES[system])
    limits = _zoom_limits([*widths, *values.reindex(list(drawn)), *band_values])
    if limits is not None:
        axis.set_xlim(*limits)
    axis.set_ylim(rows[-1].position + 0.5, rows[0].position - 0.5)
    axis.set_yticks([row.position for row in rows], [ABLATION_BY_TAG[row.system].label for row in rows])
    axis.tick_params(axis="y", length=0)
    axis.xaxis.set_major_locator(MaxNLocator(OVERVIEW_X_TICKS, steps=OVERVIEW_TICK_STEPS))
    axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    axis.set_axisbelow(True)
    axis.xaxis.grid(True)
    return _Panel(drawn, not band_values.empty, hatch_drawn, any(pd.isna(width) for width in widths))


def _overview_panel_width(rows: Sequence[_Row], ncols: int, *, ylabel: bool) -> float:
    """How wide each of `ncols` overview panels is beside its neighbours, once the row labels of `rows` (and a y label
    beside them, when `ylabel`) have taken their share of the figure width."""
    labels_in = max(len(ABLATION_BY_TAG[row.system].label) for row in rows) * TICK_CHAR_IN
    left_in = labels_in + OVERVIEW_LABEL_PAD_IN + (OVERVIEW_YLABEL_IN if ylabel else 0.0)
    return (FIGURE_WIDTH_IN - left_in) / ncols - OVERVIEW_PANEL_GAP_IN


def _panel_title(title: str, panel_width_in: float) -> str:
    """`title` broken between words into as few lines as fit a panel `panel_width_in` wide, so that no title runs into
    its neighbour's, and those lines as even as their number allows (`Recall at / precision 0.785`, not `Recall at
    precision / 0.785`)."""
    width = max(1, int(panel_width_in / PANEL_TITLE_CHAR_IN))
    lines = len(textwrap.wrap(title, width=width, break_long_words=False))
    even = next(
        narrow for narrow in range(1, width + 1)
        if len(textwrap.wrap(title, width=narrow, break_long_words=False)) <= lines
    )
    return textwrap.fill(title, width=even, break_long_words=False)


def _overview_height(rows: Sequence[_Row], title_lines: Sequence[int]) -> float:
    """The height the rows of overview panels take, each holding a bar row per `rows` under titles of `title_lines`
    lines (one entry per row of panels)."""
    bars_in = (rows[-1].position + 1) * OVERVIEW_ROW_HEIGHT_IN
    return sum(bars_in + OVERVIEW_FOOT_IN + OVERVIEW_TITLE_LINE_IN * lines for lines in title_lines)


def _natural_key(label: str) -> list[int | str]:
    """A sort key that orders the numbers inside a label by value, so \"10 frames\" sorts after \"5 frames\"."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", label)]


def _reference_handles(systems: Iterable[str]) -> list[Line2D]:
    return [Line2D([], [], label=display_name(system), **REFERENCE_STYLES[system]) for system in systems]


def _band_handle(band: Sequence[str]) -> Patch:
    """The legend entry of the shaded band, naming its checkpoints by step."""
    steps = sorted(step for step in map(checkpoint_step, band) if step is not None)
    names = f"steps {steps[0]}–{steps[-1]}" if len(steps) == len(band) else ", ".join(map(display_name, band))
    return Patch(color=BAND_COLOR, label=f"{PII_RADAR}, {names}")


def _hatch_handle(label: str) -> Patch:
    return Patch(facecolor="0.55", edgecolor=HATCH_COLOR, hatch=HATCH, linewidth=0, label=label)


def _text_handle(label: str) -> Line2D:
    """A legend entry that only explains a mark written into the panels, such as `n/a`."""
    return Line2D([], [], linestyle="none", label=label)


def _panel_handles(
    panels: Sequence[_Panel], references: Sequence[str], band: Sequence[str], *, hatch_label: str, missing_label: str
) -> list[Line2D | Patch]:
    """The legend entries of what any of `panels` drew, references first in their given order."""
    drawn = {system for panel in panels for system in panel.references}
    handles: list[Line2D | Patch] = _reference_handles(system for system in references if system in drawn)
    if any(panel.band for panel in panels):
        handles.append(_band_handle(band))
    if hatch_label and any(panel.hatched for panel in panels):
        handles.append(_hatch_handle(hatch_label))
    if missing_label and any(panel.missing for panel in panels):
        handles.append(_text_handle(missing_label))
    return handles


def _legend_layout(handles: Sequence[Line2D | Patch]) -> tuple[int, int]:
    """The most legend columns whose labels fit the figure width, filled column by column as matplotlib fills them,
    and the rows they take."""
    labels = [handle.get_label() for handle in handles]
    for ncol in range(len(labels), 0, -1):
        rows, large = divmod(len(labels), ncol)
        sizes = [rows + 1] * large + [rows] * (ncol - large)
        starts = np.cumsum([0, *sizes[:-1]])
        width = sum(
            max(len(label) for label in labels[start:start + size]) + LEGEND_HANDLE_CHARS
            for start, size in zip(starts, sizes) if size
        )
        if width <= LEGEND_CHARS:
            return ncol, max(sizes)
    return 1, len(labels)


def _finish(
    figure: Figure, handles: Sequence[Line2D | Patch], title: str, body_height_in: float, *, legend_title: str = ""
) -> None:
    """The figure legend under the panels and the title above them, the figure as tall as panels, title and legend
    together need. An empty title draws none and takes no height. `legend_title` heads the legend as one more row."""
    ncol, entry_rows = _legend_layout(handles) if handles else (1, 0)
    rows = entry_rows + bool(legend_title)
    if handles:
        figure.legend(
            handles=handles, loc="outside lower center", ncol=ncol, title=legend_title or None,
            title_fontsize=plt.rcParams["legend.fontsize"],
        )
    if title:
        figure.suptitle(title)
    title_lines = title.count("\n") + 1 if title else 0
    figure.set_size_inches(
        FIGURE_WIDTH_IN, body_height_in + TITLE_LINE_HEIGHT_IN * title_lines + LEGEND_ROW_HEIGHT_IN * rows + 0.1
    )


def detection_figure(
    sweep: pd.DataFrame,
    parameter: str,
    threshold: float,
    *,
    references: Sequence[str] = RADAR_LINES,
    band: Sequence[str] = NOISE_BAND,
    benchmark: str = POOLED_BENCHMARK,
) -> Figure:
    """What one parameter's ablations select at copy threshold `threshold`, against PII-RADAR: precision, recall and F1,
    one panel each, token level on top and span level below. A bar per ablation at its setting; every reference is a
    line across the panel and PII-RADAR's step range a band."""
    rows = at_threshold(sweep, threshold, benchmark=benchmark)
    members = _members(parameter, rows.scrubber)
    levels = mask_coverage.LEVELS
    panel_width_in = FIGURE_WIDTH_IN / len(METRICS)
    figure, axes = plt.subplots(len(levels), len(METRICS), squeeze=False, layout="constrained")
    panels: list[_Panel] = []
    for level_axes, level in zip(axes, levels, strict=True):
        level_rows = rows[rows.level.eq(level)].set_index("scrubber")
        for axis, metric in zip(level_axes, METRICS, strict=True):
            panels.append(_bar_panel(axis, level_rows[metric], members, parameter, references=references, band=band,
                                     panel_width_in=panel_width_in))
            axis.set_title(METRIC_NAMES[metric])
        level_axes[0].set_ylabel(f"{mask_coverage.LEVEL_NAMES[level]} level")
    handles = _panel_handles(panels, references, band, hatch_label="", missing_label=f"{MISSING_TEXT}: no score")
    title = _title(parameter, f"copy threshold {threshold:g}", set(rows.scrubber), "sweep")
    _finish(figure, handles, title, PANEL_ROW_HEIGHT_IN * len(levels))
    return figure


# Added after an axis label: higher is better along that axis.
BETTER_ARROW: Final = r" $\rightarrow$"


def tradeoff_figure(
    sweep: pd.DataFrame,
    parameter: str,
    *,
    references: Sequence[str] = RADAR_LINES,
    band: Sequence[str] = NOISE_BAND,
    marked_threshold: float | None = None,
    benchmark: str = POOLED_BENCHMARK,
    with_title: bool = True,
    better_arrows: bool = False,
    setting_suffix: str | None = None,
) -> Figure:
    """The precision-recall path each of one parameter's ablations traces over the copy-threshold grid, token level
    left and span level right, against PII-RADAR's paths in their line styles; the band's other checkpoints are thin
    grey paths. Each path runs from the grid's lowest threshold (left) to its highest (right), and `marked_threshold`
    rings every path's point at that threshold. `with_title=False` leaves out the figure title, for a paper caption.
    `better_arrows=True` puts an arrow after both axis labels, pointing the way the values get better.
    `setting_suffix` names every line by its setting alone, followed by that text ("×" gives 3×, 10×, 30×), under
    a legend title that names the parameter; PII-RADAR at the ablations' step sits among the settings, where its
    own setting sorts."""
    rows = sweep[sweep.benchmark.eq(benchmark)]
    if rows.empty:
        raise ValueError(f"No sweep rows for {benchmark!r}")
    members = _members(parameter, rows.scrubber)
    present = set(rows.scrubber)
    shown = [system for system in references if system in present]
    neighbours = [system for system in band if system not in references and system in present]
    colors = dict(zip(members, SETTING_COLORS))
    markers = dict(zip(members, cycle(SETTING_MARKERS)))
    levels = mask_coverage.LEVELS
    arrow = BETTER_ARROW if better_arrows else ""
    figure, axes = plt.subplots(1, len(levels), squeeze=False, layout="constrained")
    for axis, level in zip(axes[0], levels, strict=True):
        level_rows = rows[rows.level.eq(level)].sort_values("copy_threshold")
        for system in [*neighbours, *shown]:
            path = level_rows[level_rows.scrubber.eq(system)]
            axis.plot(path.recall, path.precision, marker="o", markersize=2, zorder=2, **REFERENCE_STYLES[system])
        for system in members:
            path = level_rows[level_rows.scrubber.eq(system)]
            axis.plot(path.recall, path.precision, color=colors[system], marker=markers[system], markersize=3.5,
                      linewidth=1.3, zorder=3)
        if marked_threshold is not None:
            marked = level_rows[
                level_rows.copy_threshold.eq(marked_threshold) & level_rows.scrubber.isin([*members, *shown])
            ]
            axis.scatter(marked.recall, marked.precision, s=40, facecolors="none", edgecolors="black",
                         linewidths=0.7, zorder=4)
        axis.set_title(f"{mask_coverage.LEVEL_NAMES[level]} level")
        axis.set_xlabel("Recall" + arrow)
        axis.grid(True)
    axes[0][0].set_ylabel("Precision" + arrow)
    by_setting = setting_suffix is not None
    handles: list[Line2D | Patch] = [
        Line2D([], [], color=colors[system], marker=markers[system], markersize=3.5, linewidth=1.3,
               label=f"{ABLATION_BY_TAG[system].setting(parameter)}{setting_suffix}" if by_setting
               else display_name(system))
        for system in members
    ]
    named_baseline = by_setting and BASELINE in shown
    if named_baseline:
        baseline_label = f"{RADAR_SETTING_BY_PARAMETER[parameter]}{setting_suffix}"
        setting_keys = [_natural_key(str(handle.get_label())) for handle in handles]
        handles.insert(
            bisect(setting_keys, _natural_key(baseline_label)),
            Line2D([], [], label=baseline_label, **REFERENCE_STYLES[BASELINE]),
        )
    handles += _reference_handles(system for system in shown if not (named_baseline and system == BASELINE))
    if neighbours:
        steps = ", ".join(str(checkpoint_step(system)) for system in neighbours)
        handles.append(Line2D([], [], label=f"{PII_RADAR}, steps {steps}", **REFERENCE_STYLES[neighbours[0]]))
    if marked_threshold is not None:
        handles.append(Line2D([], [], marker="o", markersize=6, markerfacecolor="none", markeredgecolor="black",
                              linestyle="none", label=f"Copy threshold {marked_threshold:g}"))
    thresholds = sorted(rows.copy_threshold.unique())
    detail = f"copy threshold {thresholds[0]:g} (left) to {thresholds[-1]:g} (right)"
    _finish(figure, handles, _title(parameter, detail, present, "sweep") if with_title else "", TRADEOFF_HEIGHT_IN,
            legend_title=parameter if by_setting else "")
    return figure


def shares_figure(
    table: pd.DataFrame,
    parameter: str,
    panels: Sequence[str],
    *,
    panel_name: Callable[[str], str] = str,
    references: Sequence[str] = (*RADAR_LINES, GOLD),
    band: Sequence[str] = NOISE_BAND,
    hatched: Collection[str] = (),
    hatch_panels: Collection[str] | None = None,
    hatch_label: str = "",
    missing_label: str = f"{MISSING_TEXT}: no value",
    ncols: int = SHARE_PANEL_COLUMNS,
    ylabel: str = "",
    title: str = "",
) -> Figure:
    """Each of `panels` -- columns of `table`, a table indexed by system -- as one bar panel of one parameter's
    ablations against PII-RADAR's lines (and the Ground Truth's, where it has a value), in a grid `ncols` wide with
    `ylabel` beside the first panel of every row. `hatched` systems (a run read against borrowed profiles) are hatched
    in `hatch_panels` (every panel when None) and named by `hatch_label`. A panel that is no column of the table is left
    out, a missing value draws no bar (`n/a`, explained by `missing_label`) or no line, and a registered ablation of the
    parameter absent from the table is named under the title."""
    shown_panels = [panel for panel in panels if panel in table.columns]
    if not shown_panels:
        raise ValueError(f"None of {list(panels)} is a column of the table")
    members = _members(parameter, table.index)
    ncols = min(ncols, len(shown_panels))
    nrows = math.ceil(len(shown_panels) / ncols)
    figure, axes = plt.subplots(nrows, ncols, squeeze=False, layout="constrained")
    drawn: list[_Panel] = []
    for axis, panel in zip(axes.flat, shown_panels):
        panel_hatched = [
            system for system in members if system in hatched and (hatch_panels is None or panel in hatch_panels)
        ]
        drawn.append(_bar_panel(axis, table[panel], members, parameter, references=references, band=band,
                                panel_width_in=FIGURE_WIDTH_IN / ncols, hatched=panel_hatched))
        axis.set_title(panel_name(panel))
    for axis in list(axes.flat)[len(shown_panels):]:
        axis.set_visible(False)
    if ylabel:
        for row in axes:
            row[0].set_ylabel(ylabel)
    handles = _panel_handles(drawn, references, band, hatch_label=hatch_label, missing_label=missing_label)
    _finish(figure, handles, _title(parameter, title, set(table.index), "table"), PANEL_ROW_HEIGHT_IN * nrows)
    return figure


def detection_overview_figure(
    sweep: pd.DataFrame,
    threshold: float,
    *,
    references: Sequence[str] = RADAR_LINES,
    band: Sequence[str] = NOISE_BAND,
    benchmark: str = POOLED_BENCHMARK,
) -> Figure:
    """What every parameter's ablations select at copy threshold `threshold`, against PII-RADAR: precision, recall and
    F1, one panel each, token level on top and span level below, with a horizontal bar per ablation. The rows run
    parameter by parameter (`_overview_rows`), each labelled once at the left by the ablation's table label;
    PII-RADAR's lines and band run down every panel."""
    scores = at_threshold(sweep, threshold, benchmark=benchmark)
    rows = _overview_rows(_groups(scores.scrubber))
    levels = mask_coverage.LEVELS
    panel_width_in = _overview_panel_width(rows, len(METRICS), ylabel=True)
    titles = [_panel_title(METRIC_NAMES[metric], panel_width_in) for metric in METRICS]
    figure, axes = plt.subplots(len(levels), len(METRICS), sharey=True, squeeze=False, layout="constrained")
    figure.get_layout_engine().set(wspace=OVERVIEW_WSPACE)
    panels: list[_Panel] = []
    for level_axes, level in zip(axes, levels, strict=True):
        level_scores = scores[scores.level.eq(level)].set_index("scrubber")
        for axis, metric, title in zip(level_axes, METRICS, titles, strict=True):
            panels.append(_overview_panel(axis, level_scores[metric], rows, references=references, band=band))
            axis.set_title(title)
        level_axes[0].set_ylabel(f"{mask_coverage.LEVEL_NAMES[level]} level")
    handles = _panel_handles(panels, references, band, hatch_label="", missing_label=f"{MISSING_TEXT}: no score")
    title_lines = [max(title.count("\n") + 1 for title in titles)] * len(levels)
    _finish(
        figure, handles, _overview_title(f"copy threshold {threshold:g}", set(scores.scrubber), "sweep"),
        _overview_height(rows, title_lines),
    )
    return figure


def shares_overview_figure(
    table: pd.DataFrame,
    panels: Sequence[str],
    *,
    panel_name: Callable[[str], str] = str,
    references: Sequence[str] = (*RADAR_LINES, GOLD),
    band: Sequence[str] = NOISE_BAND,
    hatched: Collection[str] = (),
    hatch_panels: Collection[str] | None = None,
    hatch_label: str = "",
    missing_label: str = f"{MISSING_TEXT}: no value",
    ncols: int = SHARE_PANEL_COLUMNS,
    ylabel: str = "",
    title: str = "",
) -> Figure:
    """Each of `panels` -- columns of `table`, a table indexed by system -- as one overview panel of every parameter's
    ablations, a horizontal bar per ablation against PII-RADAR's lines (and the Ground Truth's, where it has a value),
    in a grid `ncols` wide. The rows run parameter by parameter (`_overview_rows`), labelled once at the left of each
    row of panels; `ylabel` names the value axis under the first panel of every row of panels. Hatching and
    missing values follow `shares_figure`."""
    shown_panels = [panel for panel in panels if panel in table.columns]
    if not shown_panels:
        raise ValueError(f"None of {list(panels)} is a column of the table")
    rows = _overview_rows(_groups(table.index))
    ncols = min(ncols, len(shown_panels))
    nrows = math.ceil(len(shown_panels) / ncols)
    panel_width_in = _overview_panel_width(rows, ncols, ylabel=False)
    titles = [_panel_title(panel_name(panel), panel_width_in) for panel in shown_panels]
    figure, axes = plt.subplots(nrows, ncols, sharey=True, squeeze=False, layout="constrained")
    figure.get_layout_engine().set(wspace=OVERVIEW_WSPACE)
    drawn: list[_Panel] = []
    for axis, panel, panel_title in zip(axes.flat, shown_panels, titles):
        panel_hatched = [
            row.system for row in rows if row.system in hatched and (hatch_panels is None or panel in hatch_panels)
        ]
        drawn.append(_overview_panel(axis, table[panel], rows, references=references, band=band,
                                     hatched=panel_hatched))
        axis.set_title(panel_title)
    for axis in list(axes.flat)[len(shown_panels):]:
        axis.set_visible(False)
    if ylabel:
        for row in axes:
            row[0].set_xlabel(ylabel)
    title_lines = [
        max(panel_title.count("\n") + 1 for panel_title in titles[start:start + ncols])
        for start in range(0, len(titles), ncols)
    ]
    handles = _panel_handles(drawn, references, band, hatch_label=hatch_label, missing_label=missing_label)
    _finish(
        figure, handles, _overview_title(title, set(table.index), "table"),
        _overview_height(rows, title_lines) + (OVERVIEW_TITLE_LINE_IN * nrows if ylabel else 0.0),
    )
    return figure
