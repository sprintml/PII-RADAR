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

One caveat the dump itself carries: ``pii_in_training`` is the extraction run's
own story-level flag, and for ``name`` targets of this corpus it reports every
value as surviving even where the scrubber replaced it, which contradicts the
recorded name TPRs. Names are therefore left out of the default selection;
``min_baseline_hits`` is the other guard, for a cell whose denominator is too
few events to divide by.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

from .data import REPO, DataError
from .mia_data import BASELINE_STRATEGY, MIN_FNR_PCT, STRATEGY_ALIASES
from .paper import LiveFiles, PaperPlot, PaperStyle, PaperTable, grid, log_yaxis, rc
from .style import COLORS, MARKERS, PII_LABELS, PII_ORDER, paper_style

DEFAULT_CONFIG = REPO / "config/visualization/extraction.yaml"
# The checkpoint every figure reads: nothing comes back before epoch 15 and
# almost everything between 15 and 20, so the last one is the attack's result.
EPOCH = 20
MOCKAROO = "mockaroo"
# One run per model, named by the directory the dump came from. The unscrubbed
# arm is not declared: it is the run whose own `scrubber` column says
# scenario0, which is also the denominator of every gain.
RUNS = [
    f"{MOCKAROO}/olmo_privasis_only_scenario0_mockaroo_ref_0_ep20.parquet",
    f"{MOCKAROO}/olmo_privasis_only_openpipe_mockaroo_ref_0_ep20.parquet",
    f"{MOCKAROO}/olmo_privasis_only_piiranha_mockaroo_ref_0_ep20.parquet",
    f"{MOCKAROO}/olmo_privasis_only_presidio_mockaroo_ref_0_ep20.parquet",
    f"{MOCKAROO}/olmo_privasis_only_privacy_filter_mockaroo_ref_0_ep20.parquet",
]
# Names are excluded until the survivor flag is fixed upstream (see the module
# docstring); add "name" to a recipe's `pii_types` to draw them anyway.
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

LABELS = {
    **PII_LABELS,
    BASELINE_STRATEGY: "No scrubbing",
    "openpipe": "OpenPipe",
    "piiranha": "PIIRanha",
    "presidio": "Presidio",
    "privacy_filter": "Privacy filter",
    "privasis_cleaner": "PrivASIS",
    "scrubadub": "scrubadub",
    "openpipe_regen": "OpenPipe + ReGen",
    "anonymizer_1_7b": "Anonymizer 1.7B",
    "anonymizer_4b": "Anonymizer 4B",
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

        def parse(raw):
            document = yaml.safe_load(raw)
            if document.get("version") != 1:
                raise DataError("Expected detection-rate file version 1")
            frame = pd.DataFrame(
                [
                    {"pii_type": pii, "strategy": STRATEGY_ALIASES.get(strategy, strategy), "detection_pct": 100 * rate}
                    for pii, values in document["rates"].items()
                    for strategy, rate in values.items()
                ]
            )
            if not frame.detection_pct.between(0, 100).all():
                raise DataError("Detection TPR must be in [0, 1]")
            # The floor is a property of the corpus, not of the measurement.
            frame["detection_pct"] = frame.detection_pct.clip(upper=100 - MIN_FNR_PCT)
            return frame

        return self.read(self.config["detection_rates"], parse, kind="detection").copy()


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
    if heading:
        handles, labels = [Line2D([], [], linestyle="none", marker=""), *handles], [heading, *labels]
    ax.figure.legend(handles, labels, loc="outside upper center", ncol=style.legend_columns or len(labels),
                     frameon=False)  # fmt: skip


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
    )


COLUMNS = [
    ("strategy", "Scrubber"),
    ("pii_type", "PII type"),
    ("detection_pct", r"Detection \%"),
    ("gain", "Gain"),
    ("verbatim_pct", r"Verbatim \%"),
    ("survivor_pct", r"Survivors \%"),
    ("prompted", "Prompted"),
    ("survivors", "Survivors"),
    ("hits", "Hits"),
    ("baseline_hits", "Unscrubbed hits"),
]


def table_extraction_gain_relation(
    data=None,
    *,
    runs=None,
    epoch=EPOCH,
    pii_types=None,
    strategies="all",
    min_targets=30,
    min_baseline_hits=0,
):
    if int(epoch) != epoch or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    if min(int(min_targets), int(min_baseline_hits)) < 0:
        raise ValueError("min_targets and min_baseline_hits must be nonnegative integers")
    data = _start(data)
    runs = list(runs or RUNS)
    frame = pd.concat([data.records(run) for run in runs], ignore_index=True)
    # One corpus at a time: two fills draw different values for different
    # people, so a gain across them would pair unrelated training texts.
    if frame.dataset.nunique() != 1:
        raise DataError(f"Runs span corpora {sorted(frame.dataset.unique())}; select one per figure")
    frame = frame[frame.epoch.eq(epoch)]
    if frame.empty:
        raise DataError(f"No records at epoch {epoch}")
    pii_types = PII_TYPES if pii_types is None else list(pii_types)
    if unknown := [pii for pii in pii_types if pii not in set(frame.pii_type)]:
        raise DataError(f"No run supplies PII type {unknown}")
    frame = frame[frame.pii_type.isin(pii_types)]
    # The baseline stays in for the denominator even when it is not drawn.
    drawn = _strategies(list(dict.fromkeys(frame.scrubber)), strategies)
    frame = frame[frame.scrubber.isin([*drawn, BASELINE_STRATEGY])]
    points = _points(frame, min_targets=min_targets, min_baseline_hits=min_baseline_hits)
    points = points[points.strategy.isin(drawn)].reset_index(drop=True)
    points = points.merge(data.detection(), on=["strategy", "pii_type"], how="left", validate="many_to_one")
    parameters = dict(
        runs=runs,
        epoch=int(epoch),
        pii_types=pii_types,
        strategies=strategies,
        min_targets=int(min_targets),
        min_baseline_hits=int(min_baseline_hits),
    )
    return PaperTable.build(
        data,
        "extraction_gain_relation",
        points,
        _caption(parameters, points),
        parameters,
        COLUMNS,
        labels=LABELS,
    )


# --- plots ------------------------------------------------------------------------------


def plot_extraction_gain_relation(data=None, *, style=None, **options):
    """Detection rate (x) against extraction gain (y), one series per PII type.

    One panel: the relation is one cohort of models, and the PII types are the
    series. Gain 1.0 is marked and named, so a series crossing it is a treatment
    whose residue became more extractable than the unscrubbed corpus.
    """
    table = table_extraction_gain_relation(data, **options)
    style = style or PaperStyle(width_pt=260, height_in=2.4, yscale="log", legend="inside", legend_columns=1)
    frame = table.data.dropna(subset=["gain", "detection_pct"])
    if frame.empty:
        raise DataError("No drawable point: every selected cell lacks a gain or a detection rate")
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, 1, columns=1, height=2.4)
        ax = axes.flat[0]
        ax.axhline(1.0, zorder=0, **BASELINE_LINE)
        legend = {}
        for i, pii_type in enumerate(_piis(frame.pii_type)):
            # A type's points join in detection order: the line is how that one
            # PII type reads across the scrubbers, not a fit.
            points = frame[frame.pii_type.eq(pii_type)].sort_values("detection_pct")
            label = _label(pii_type, style)
            (artist,) = ax.plot(
                points.detection_pct,
                points.gain,
                MARKERS[i % len(MARKERS)],
                linestyle="-",
                linewidth=style.linewidth * 0.7,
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
                        (point.detection_pct, point.gain),
                        fontsize=style.font_size - 2,
                        xytext=(2, 2),
                        textcoords="offset points",
                    )
        # Last, after the series: the level they are read against.
        legend[_label(BASELINE_STRATEGY, style)] = Line2D([], [], **BASELINE_LINE)
        ax.set(
            xlabel="PII Detection Rate (%)",
            ylabel="Extraction Gain",
            title=_label(table.parameters.get("cohort", ""), style) if style.panel_titles else "",
            xlim=style.xlim or _detection_limits(frame),
        )
        ax.grid()
        limits = style.ylim or _gain_limits(frame.gain, log=style.yscale == "log")
        log_yaxis(ax, limits) if style.yscale == "log" else ax.set_ylim(limits)
        _series_legend(ax, legend, style, heading="PII Type:")
    return PaperPlot(fig, axes, table, style)


# --- registry ----------------------------------------------------------------------------

VISUALS = {"extraction_gain_relation": "extraction_gain_relation"}
PLOTS = {name: globals()[f"plot_{target}"] for name, target in VISUALS.items()}
TABLES = {name: globals()[f"table_{target}"] for name, target in VISUALS.items()}
