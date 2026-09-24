"""Extraction paper visuals from the attack records of pii_masker's extraction runs.

The input boundary is that project's parquet dump: one row per prompted PII
target per checkpoint, carrying whether the value stood in the model's training
text (``pii_in_training``) and whether the continuation reproduced it verbatim
(``normalized_extraction``). Nothing is re-inferred and no generation is scored
here.

Every visual plots **extraction gain**: the share of a treatment's surviving PII
values its model hands back verbatim, over the share the unscrubbed model hands
back of the *same* values. 1.0 means a treatment's residue is no more
extractable than it would be with no scrubbing at all; above it, the treatment
removed most of the corpus's PII and the model memorised what was left. The
counts behind the ratio stay in the exported table.

The x axis is the recorded detection TPR of ``mia_detection.yaml``, the same file
the MIA family reads, so an extraction figure and an RMIA figure are read
against one measurement rather than two.

Only the false-negative reading is ported. The kbit weighting and the surrogate
readings of pii_masker's own notebook need the rewritten corpora and residue
labels, which this dump does not carry.

Names are left out of the default selection, for a reason that differs by
corpus. In the nemotron dump the survivor flag agrees with the recorded rates,
but the unscrubbed model hands back only 13 of 2,915 prompted names, so every
name cell rests on a denominator of two hits or fewer. In the older mockaroo
dump the flag itself is wrong: it is that run's story-level flag and marks every
name as surviving even where the scrubber replaced it. ``min_baseline_hits`` is
the general form of the first guard, for any cell whose denominator is too few
events to divide by.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .data import REPO, DataError
from .mia_data import (
    BASELINE_STRATEGY,
    MIN_FNR_PCT,
    STRATEGY_ALIASES,
    mean_over_pii,
    parse_detection_rates,
    twin_of,
    with_detection,
)
from .mia import _order
from .paper import LiveFiles, PaperPlot, PaperStyle, PaperTable, grid, log_yaxis, rc
from .style import COLORS, INK, MARKERS, PII_LABELS, PII_ORDER, paper_style

DEFAULT_CONFIG = REPO / "config/visualization/extraction.yaml"
# The checkpoint every figure reads: nothing comes back before epoch 15 and
# almost everything between 15 and 20, so the last one is the attack's result.
EPOCH = 20
NEMOTRON = "nemotron"
# One run per model, named by the directory the dump came from. The unscrubbed
# arm is not declared: it is the run whose own `scrubber` column says
# scenario0, which is also the denominator of every gain. These are the
# nemotron-trained models, the same eight treatments the MIA scrubber and
# rewrite visuals attack, so the two families read one set of models and one set
# of rates. ReGen is left out as it is there; its run is
# `olmo_nemotron_only_regen_lora_2x_ref_0_ep20.parquet`, and adding that line
# draws it.
BASELINE_RUN = f"{NEMOTRON}/olmo_nemotron_only_scenario0_ref_0_ep20.parquet"
# The same split the MIA visuals draw, one figure each: scrubbers that detect
# and mask PII, and models that rewrite the document instead. The unscrubbed run
# is in both, because each figure divides by the arm of its own corpus.
SCRUBBER_RUNS = [
    BASELINE_RUN,
    f"{NEMOTRON}/olmo_nemotron_only_openpipe_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_piiranha_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_presidio_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_privacy_filter_ref_0_ep20.parquet",
]
REWRITE_RUNS = [
    BASELINE_RUN,
    f"{NEMOTRON}/olmo_nemotron_only_openpipe_regen_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_privasis_cleaner_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_privasis_cleaner_4b_ref_0_ep20.parquet",
    f"{NEMOTRON}/olmo_nemotron_only_anonymizer_4b_ref_0_ep20.parquet",
]
# Names are excluded because no corpus supplies a denominator worth dividing by
# (see the module docstring); add "name" to a recipe's `pii_types` anyway.
PII_TYPES = ["credit_card|number", "email", "phone_number", "public_ipv4"]
REQUIRED = ("scrubber", "dataset", "pii_type", "pii", "epoch", "pii_in_training", "normalized_extraction")
# A target is the value itself, not the person: the two corpus fills share
# values across different people, so a gain pairs like value with like value.
TARGET = ["pii_type", "pii"]
SURVIVOR, VERBATIM = "pii_in_training", "normalized_extraction"
# Fallback span for a selection whose rates are all unmeasured.
DETECTION_XLIM = (-3, 103)
# Gain 1.0, the unscrubbed level: one style for the line the panel draws and for
# the legend entry that names it.
BASELINE_LINE = dict(color="0.55", linewidth=0.8, linestyle=(0, (4, 3)))
# Layers of one figure, as in the MIA family: the treatments it is about, and a
# backdrop cohort drawn behind them in open grey to be read against.
TREATMENT_LAYER, REFERENCE_LAYER = "treatment", "reference"
REFERENCE_COLOR = "0.6"
# Y quantities an exploration plot draws, one panel each: the column, the axis
# label and the level the panel marks (None: none).
QUANTITIES = {
    "gain": ("gain", "Extraction Gain", 1.0),
    "attack": ("verbatim_pct", "Verbatim, treatment (%)", None),
    "baseline": ("baseline_pct", "Verbatim, unscrubbed (%)", None),
}

LABELS = {
    **PII_LABELS,
    BASELINE_STRATEGY: "No scrubbing",
    "openpipe": "OpenPipe Mask",
    "piiranha": "PIIRanha",
    "presidio": "Presidio",
    "privacy_filter": "Privacy filter",
    "privasis": "PrivASIS",
    "privasis_cleaner_4b": "PrivASIS 4B",
    "scrubadub": "scrubadub",
    "openpipe_regen": "OpenPipe Rewrite",
    "anonymizer_1_7b": "Anonymizer 1.7B",
    "anonymizer_4b": "Anonymizer 4B",
    "regen_lora_2x": "ReGen",
    "regen_text": "ReGen-Text",
}


def load_config(path=DEFAULT_CONFIG) -> dict:
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected extraction catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root", "detection_rates"):
        config[key] = root / config[key]
    return {**config, "config_path": path, "repository_root": root}


def _records(raw):
    frame = pd.read_parquet(io.BytesIO(raw))
    if missing := set(REQUIRED) - set(frame):
        raise DataError(f"Extraction records are missing columns: {sorted(missing)}")
    frame = frame[list(REQUIRED)].copy()
    if frame.empty or frame[[SURVIVOR, VERBATIM]].isna().any().any():
        raise DataError("Extraction records must have nonempty, complete survivor/verbatim flags")
    for flag in (SURVIVOR, VERBATIM):
        frame[flag] = frame[flag].astype(bool)
    frame["epoch"] = pd.to_numeric(frame.epoch, errors="raise").astype(int)
    if frame.scrubber.nunique() != 1:
        raise DataError(f"One run per file; {sorted(frame.scrubber.unique())} share this one")
    # The same fold the MIA family applies to a model name: `privasis_cleaner`
    # is the producer's second spelling of the cleaner this rate file calls
    # `privasis`, so one treatment keeps one name across the two families.
    frame["scrubber"] = frame.scrubber.map(lambda name: STRATEGY_ALIASES.get(name, name))
    return frame


class ExtractionData(LiveFiles):
    """Lazy live-file reader for notebooks and the paper watch loop."""

    family = "extraction"

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = load_config(config) if not isinstance(config, dict) else config
        super().__init__(Path(data_root or self.config["data_root"]).absolute())

    def records(self, parquet):
        """One attack run's rows, validated to the columns every visual needs."""
        return self.read(parquet, _records, kind="parquet")

    def detection(self):
        """The recorded detection TPRs, read exactly as the MIA family reads them."""
        return self.read(self.config["detection_rates"], parse_detection_rates, kind="detection").copy()


# --- shared helpers -------------------------------------------------------------------


@lru_cache(maxsize=1)
def _default_data():
    return ExtractionData()


def _start(data):
    data = data or _default_data()
    data.begin()
    return data


def _label(value, style=None):
    value = str(value)
    return (style.labels if style else {}).get(value, LABELS.get(value, value))


def _piis(values):
    known = [pii for pii in PII_ORDER if pii in set(values)]
    return known + sorted(set(values) - set(known))


def _strategies(values, selection):
    """The drawn strategies, in the order the runs were named."""
    if selection == "all":
        return [name for name in values if name != BASELINE_STRATEGY]
    if not isinstance(selection, (list, tuple)) or not all(isinstance(name, str) for name in selection):
        raise ValueError("strategies must be 'all' or a list of names")
    if unknown := [name for name in selection if name not in set(values)]:
        raise DataError(f"No run supplies strategy {unknown}; loaded {sorted(set(values))}")
    return list(selection)


def _cell(group, baseline, *, min_targets, min_baseline_hits):
    """One (strategy, PII type) point: the gain and every count behind it.

    The gain divides the treatment's verbatim hits on its survivors by the
    unscrubbed model's hits on those same values, so a value's own
    extractability cancels and what is left is what the treatment's training
    text did to it.
    """
    survivors = group[group[SURVIVOR]]
    hit = survivors[VERBATIM].to_numpy(dtype=float)
    paired = baseline.reindex(pd.MultiIndex.from_frame(survivors[TARGET]))
    matched = paired.notna().to_numpy()
    base_hits = float(paired.to_numpy(dtype=float)[matched].sum()) if matched.any() else 0.0
    drawable = len(group) >= min_targets and base_hits >= max(min_baseline_hits, 1)
    return {
        "prompted": len(group),
        "survivors": len(survivors),
        "matched": int(matched.sum()),
        "hits": int(hit.sum()),
        "baseline_hits": int(base_hits),
        "survivor_pct": 100 * len(survivors) / len(group),
        "verbatim_pct": 100 * float(hit.mean()) if len(survivors) else np.nan,
        # The gain's denominator as a rate: the unscrubbed model on the same values.
        "baseline_pct": 100 * base_hits / matched.sum() if matched.any() else np.nan,
        # A denominator of no hits leaves the ratio undefined, never infinite.
        "gain": float(hit[matched].sum()) / base_hits if drawable else np.nan,
    }


def _points(frame, *, min_targets, min_baseline_hits):
    baseline = frame[frame.scrubber.eq(BASELINE_STRATEGY)]
    if baseline.empty:
        raise DataError(f"No {BASELINE_STRATEGY} run among the selected ones; it is every gain's denominator")
    verbatim = baseline.drop_duplicates(TARGET).set_index(TARGET)[VERBATIM].astype(float)
    rows = []
    for (strategy, pii_type), group in frame.groupby(["scrubber", "pii_type"], sort=False):
        rows.append(
            {
                "strategy": strategy,
                "pii_type": pii_type,
                **_cell(group, verbatim, min_targets=min_targets, min_baseline_hits=min_baseline_hits),
            }
        )
    return pd.DataFrame(rows)


def _detection_limits(frame):
    """Span the recorded rates with a margin, so no marker sits on the frame."""
    rates = frame.detection_pct.dropna()
    if rates.empty:
        return DETECTION_XLIM
    low, high = float(rates.min()), float(rates.max())
    padding = max(1.0, 0.06 * (high - low))
    return low - padding, high + padding


def _gain_limits(gains, *, log):
    """Limits holding every drawn gain and the 1.0 reference the panel marks."""
    shown = gains.dropna()
    low, high = float(min(1.0, shown.min())), float(max(1.0, shown.max()))
    if log:
        # A ratio's margin is a factor, not a distance.
        margin = max(1.05, (high / low) ** 0.08)
        return low / margin, high * margin
    padding = max(0.05, 0.08 * (high - low))
    return max(0.0, low - padding), high + padding


def _series_legend(ax, entries, style, *, heading=None):
    """The series inside the panel's empty corner, or above the figure.

    The relation leaves the high-gain, low-detection corner empty, so an inside
    legend costs no panel; an outside one would spend a fifth of a single-panel
    figure's height on itself. Inside, the heading is the legend's title.
    """
    if not style.legend or not entries:
        return
    handles, labels = list(entries.values()), list(entries.keys())
    if style.legend == "inside":
        legend = ax.legend(
            handles,
            labels,
            loc="upper left",
            ncol=style.legend_columns or 1,
            title=heading,
            frameon=False,
            alignment="left",
            borderpad=0.1,
            labelspacing=0.25,
            handletextpad=0.4,
        )
        if heading:
            legend.get_title().set_fontsize(style.font_size - 1)
        return
    # Above the figure the heading is the legend's title too, not an entry
    # that takes a slot in the first column. A figure legend wider than the
    # figure is drawn past its frame, so the widest layout that fits is kept.
    fig = ax.figure
    for columns in range(min(style.legend_columns or len(labels), len(labels)), 0, -1):
        legend = fig.legend(handles, labels, loc="outside upper center", title=heading,
                            ncol=columns, frameon=False)  # fmt: skip
        if heading:
            legend.get_title().set_fontsize(style.font_size - 1)
        fig.canvas.draw()
        if columns == 1 or legend.get_window_extent().width <= fig.get_window_extent().width:
            return
        legend.remove()


# --- tables -------------------------------------------------------------------------------


def _caption(parameters, frame):
    epoch, runs = parameters["epoch"], parameters["runs"]
    guard = parameters["min_baseline_hits"]
    withheld = (
        ""
        if frame.strategy.eq(BASELINE_STRATEGY).any()
        else f"The unscrubbed {BASELINE_STRATEGY} arm is not drawn: its point is 0% detection and gain 1.0 by "
        "construction, which is the dashed line. "
    )
    return (
        f"Verbatim extraction from the models of {len(runs)} attack runs at epoch {epoch}, every prompt cut from the "
        "model's own training text and a hit the normalised value standing in the continuation. "
        "PII detection rate versus extraction gain: the share of the treatment's surviving values its model hands "
        "back, over the share the unscrubbed model hands back of the same values, so 1.0 is the unscrubbed level. "
        + withheld
        + f"A cell needs {parameters['min_targets']} prompted targets"
        + (f" and {guard} baseline hits" if guard else "")
        + " to be drawn; a cell whose unscrubbed side hands back nothing has no gain and stays N/A. "
        f"Detection rates are the recorded TPRs, floored at a {MIN_FNR_PCT:g}% FNR. "
        "Counts are single runs, not resampled, so the figure carries no error bars. "
        "Correlation is descriptive; none of this supports a causal reading."
        + (" Each point averages its treatment's per-type gain and detection rate over the PII types "
           f"({', '.join(parameters['pii_types'])}); a treatment missing any type's gain is not drawn."
           if parameters["merge_pii"] else "")
    )


def table_extraction_gain_relation(
    data=None,
    *,
    runs=None,
    epoch=EPOCH,
    pii_types=None,
    strategies="all",
    min_targets=30,
    min_baseline_hits=0,
    reference=None,
    merge_pii=False,
    twins=None,
):
    """Extraction gain per treatment and PII type, joined to its detection rate.

    ``reference`` maps one label to further runs of the same corpus, whose
    treatments are summarised the same way and kept as the backdrop layer; they
    share the unscrubbed denominator of ``runs``.
    """
    if int(epoch) != epoch or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    if min(int(min_targets), int(min_baseline_hits)) < 0:
        raise ValueError("min_targets and min_baseline_hits must be nonnegative integers")
    data = _start(data)
    runs = list(runs or SCRUBBER_RUNS)
    if reference is not None and (not isinstance(reference, dict) or len(reference) != 1):
        raise ValueError("reference maps one label to its runs")
    label, backdrop_runs = next(iter(reference.items())) if reference else (None, [])
    if shared := set(backdrop_runs) & set(runs):
        raise DataError(f"{sorted(shared)} is both drawn and in the reference cohort")
    frame = pd.concat([data.records(run).assign(run=run) for run in [*runs, *backdrop_runs]], ignore_index=True)
    # One corpus at a time: two fills draw different values for different
    # people, so a gain across them would pair unrelated training texts.
    if frame.dataset.nunique() != 1:
        raise DataError(f"Runs span corpora {sorted(frame.dataset.unique())}; select one per figure")
    # The corpus the models trained on, which the dump names in `dataset`: it is
    # half the key of a detection rate, because one scrubber removes a different
    # share of each corpus. A figure is one corpus, so it is one value here.
    corpus = str(frame.dataset.iloc[0])
    frame = frame[frame.epoch.eq(epoch)]
    if frame.empty:
        raise DataError(f"No records at epoch {epoch}")
    pii_types = PII_TYPES if pii_types is None else list(pii_types)
    if unknown := [pii for pii in pii_types if pii not in set(frame.pii_type)]:
        raise DataError(f"No run supplies PII type {unknown}")
    frame = frame[frame.pii_type.isin(pii_types)]
    # The baseline stays in for the denominator even when it is not drawn.
    backdrop = set(frame[frame.run.isin(backdrop_runs)].scrubber) - {BASELINE_STRATEGY}
    drawn = _strategies(list(dict.fromkeys(frame[frame.run.isin(runs)].scrubber)), strategies)
    if shared := backdrop & set(drawn):
        raise DataError(f"{sorted(shared)} is both drawn and in the reference cohort")
    frame = frame[frame.scrubber.isin([*drawn, *backdrop, BASELINE_STRATEGY])]
    points = _points(frame, min_targets=min_targets, min_baseline_hits=min_baseline_hits)
    points = points[points.strategy.isin([*drawn, *backdrop])].reset_index(drop=True)
    points["layer"] = np.where(points.strategy.isin(backdrop), REFERENCE_LAYER, TREATMENT_LAYER)
    points["cohort"] = np.where(points.strategy.isin(backdrop), label, "")
    points.insert(0, "corpus", corpus)
    points = with_detection(points, data.detection())
    if merge_pii:
        # One point per treatment: its rates and gain averaged over the PII types.
        points = mean_over_pii(
            points,
            ["corpus", "layer", "cohort", "strategy"],
            ["gain", "verbatim_pct", "baseline_pct", "survivor_pct", "detection_pct",
             "prompted", "survivors", "matched", "hits", "baseline_hits"],
        ).assign(twin=lambda merged: twin_of(merged.strategy, twins))  # fmt: skip
    parameters = dict(
        runs=runs,
        epoch=int(epoch),
        pii_types=pii_types,
        strategies=strategies,
        min_targets=int(min_targets),
        min_baseline_hits=int(min_baseline_hits),
        reference=reference,
        merge_pii=bool(merge_pii),
        twins=twins,
    )
    return PaperTable.build(
        data,
        "extraction_gain_relation",
        points,
        _caption(parameters, points),
        parameters,
    )


# --- plots ------------------------------------------------------------------------------


def plot_extraction_gain_relation(data=None, *, style=None, quantities=("gain",), **options):
    """Detection rate (x) against extraction gain (y), one series per PII type.

    One panel per quantity; the paper draws the gain alone, an exploration plot
    adds the verbatim rates it divides. Gain 1.0 is marked and named, so a
    series crossing it is a treatment whose residue became more extractable than
    the unscrubbed corpus.
    """
    if unknown := set(quantities) - set(QUANTITIES):
        raise ValueError(f"quantities must be among {sorted(QUANTITIES)}, not {sorted(unknown)}")
    table = table_extraction_gain_relation(data, **options)
    style = style or PaperStyle(width_pt=260, height_in=2.4, yscale="log", legend="inside", legend_columns=1)
    rated = table.data.dropna(subset=["detection_pct"])
    shown = rated.dropna(subset=["gain"])
    frame, backdrop = shown[shown.layer.eq(TREATMENT_LAYER)], shown[shown.layer.eq(REFERENCE_LAYER)]
    if frame.empty:
        raise DataError("No drawable point: every selected cell lacks a gain or a detection rate")
    # One series per PII type, or per treatment once the PII types are merged.
    merged = table.parameters["merge_pii"]
    # A merged figure's series are the rewriters, a masked twin sharing its rewriter's.
    series = "twin" if merged else "pii_type"
    # The MIA family's treatment order, so one treatment keeps its colour and marker in both.
    piis = _order(rated.twin) if merged else _piis(rated.pii_type)
    by_series = style.color_by == "series"
    # One colour per model (or layer) across both layers, treatments first.
    colored = "layer" if style.color_by == "layer" else "strategy"
    colors = {
        strategy: style.colors.get(str(strategy), COLORS[k % len(COLORS)])
        for k, strategy in enumerate(dict.fromkeys([*rated[colored][rated.layer.eq(TREATMENT_LAYER)], *rated[colored]]))
    }
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(quantities), columns=len(quantities), height=2.4)
        legend = {}
        for ax, what in zip(axes.flat, quantities):
            column, ylabel, level = QUANTITIES[what]
            # A verbatim rate stands without the gain: a cell whose denominator
            # has no hits still has both rates.
            here = rated.dropna(subset=[column])
            front, back = here[here.layer.eq(TREATMENT_LAYER)], here[here.layer.eq(REFERENCE_LAYER)]
            if level is not None:
                ax.axhline(level, zorder=0, **BASELINE_LINE)
            for i, pii_type in enumerate(piis):
                marker = MARKERS[i % len(MARKERS)]
                if not by_series:
                    # The PII types are told apart by marker shape alone.
                    for strategy, color in colors.items():
                        points = here[here[series].eq(pii_type) & here[colored].eq(strategy)]
                        ax.plot(points.detection_pct, points[column], marker, linestyle="none",
                                markersize=style.marker_size, color=color, zorder=3)  # fmt: skip
                    continue
                # Behind the series, open and a size larger, one marker shape
                # per PII type as in front: a backdrop to read the treatments against.
                marks = back[back[series].eq(pii_type)]
                ax.plot(
                    marks.detection_pct,
                    marks[column],
                    marker,
                    linestyle="none",
                    markersize=style.marker_size + 1.5,
                    markerfacecolor="none",
                    markeredgecolor=REFERENCE_COLOR,
                    markeredgewidth=0.9,
                    zorder=1,
                )
                points = front[front[series].eq(pii_type)]
                if points.empty:
                    continue
                label = _label(pii_type, style)
                (artist,) = ax.plot(
                    points.detection_pct,
                    points[column],
                    marker,
                    linestyle="none",
                    markersize=style.marker_size,
                    color=style.colors.get(str(pii_type), COLORS[i % len(COLORS)]),
                    label=label,
                    zorder=3,
                )
                legend[label] = artist
                if style.annotate:
                    for point in points.itertuples():
                        ax.annotate(
                            _label(point.strategy, style),
                            (point.detection_pct, getattr(point, column)),
                            fontsize=style.font_size - 2,
                            xytext=(2, 2),
                            textcoords="offset points",
                        )
            ax.set(
                xlabel="PII Detection Rate (%)",
                ylabel=ylabel,
                title=_label(table.parameters.get("cohort", ""), style) if style.panel_titles else "",
                xlim=style.xlim or _detection_limits(rated),
            )
            ax.grid()
            if what == "gain":
                limits = style.ylim or _gain_limits(shown.gain, log=style.yscale == "log")
                log_yaxis(ax, limits) if style.yscale == "log" else ax.set_ylim(limits)
            else:
                ax.set_ylim(0, min(100, 1.08 * float(here[column].max())))
        # PII order, not the order the panels happen to introduce them.
        piis_drawn = [_label(pii_type, style) for pii_type in piis]
        legend = {label: legend[label] for label in sorted(legend, key=piis_drawn.index)}
        if not by_series:
            # The models by colour, then the PII types by shape in neutral ink.
            for strategy, color in colors.items():
                legend[_label(strategy, style)] = Patch(color=color)
            for i, pii_type in enumerate(piis):
                legend[_label(pii_type, style)] = Line2D(
                    [], [], linestyle="none", marker=MARKERS[i % len(MARKERS)], color=INK,
                    markersize=style.marker_size,
                )  # fmt: skip
        for cohort in backdrop.cohort.unique() if by_series else []:
            legend[_label(cohort, style)] = Line2D(
                [], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=REFERENCE_COLOR,
                markeredgewidth=0.9, markersize=style.marker_size + 1.5,
            )  # fmt: skip
        # Last, after the series: the level they are read against.
        if "gain" in quantities:
            legend[_label(BASELINE_STRATEGY, style)] = Line2D([], [], **BASELINE_LINE)
        # A backdrop joins the legend, so its entries are no longer all PII types.
        heading = None if len(backdrop) or merged or not by_series else "PII Type:"
        _series_legend(axes.flat[0], legend, style, heading=heading)
    return PaperPlot(fig, axes, table, style)


# --- registry ----------------------------------------------------------------------------

# Recipe visuals, all one implementation under their own output name and
# cohort, laid out like the MIA visuals they are read beside: the scrubbers, the
# rewriters, the rewriters with the scrubbers behind them in grey, and both
# cohorts together.
VISUALS = {
    "extraction_scrubber_gain_relation": "extraction_gain_relation",
    "extraction_rewrite_gain_relation": "extraction_gain_relation",
    "extraction_rewrite_vs_scrubber_gain_relation": "extraction_gain_relation",
    "extraction_openpipe_gain_relation": "extraction_gain_relation",
    "extraction_masked_rewrite_gain_relation": "extraction_gain_relation",
    "extraction_joint_gain_relation": "extraction_gain_relation",
}
PLOTS = {name: globals()[f"plot_{target}"] for name, target in VISUALS.items()}

# Exploration plots, rendered apart from the paper figures to plots_out/explore:
# the gain beside the two verbatim rates it divides.
# Every PII type merged into one point per treatment; recipe extraction_all_pii.yaml.
ALL_PII_PLOTS = {"all_pii_extraction_masked_rewrite_gain_relation": plot_extraction_gain_relation}
EXPLORE_VISUALS = {"explore_extraction_regen": "extraction_gain_relation"}
EXPLORE_PLOTS = {name: globals()[f"plot_{target}"] for name, target in EXPLORE_VISUALS.items()}
