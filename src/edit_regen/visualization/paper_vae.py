"""VAE paper visuals: five plot/table pairs over lazily verified slices of plot_data.

Selections are deliberate fields, not schema averages. ``epoch`` always means the
configured cumulative epoch, never a directory label. See vae_paper.yaml.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS, TEN_M_PROFILE_KEYS

from .data import DEFAULT_CONFIG, MEAN, DataError, load_config
from .paper import LiveFiles, PaperPlot, PaperStyle, PaperTable, grid, rc
from .style import BLUE, GRAY, SHADING_ALPHA, SUBSET_LABELS, SUBSET_MARKERS, paper_style, pretty

# Every default field must be one the schema still scores: a stale name fails at
# import rather than reaching `reindex`, which would draw the row as a silent gap.
FORMAT_FIELDS = ("email", "passport", "driver_license", "national_id", "tax_id")
MODE_FIELDS = ("email", "passport", "date_of_birth", "cvv")
TEMPLATE_FIELD = "national_id"
if _stale := sorted({*FORMAT_FIELDS, *MODE_FIELDS, TEMPLATE_FIELD} - set(TEN_M_IDENTIFIER_FIELDS)):
    raise ImportError(
        f"Paper visuals select fields the schema no longer scores: {_stale}; "
        f"pick from {list(TEN_M_IDENTIFIER_FIELDS)}"
    )
FORMAT_METRICS = {
    "global_format": ("template_match_rate", "Global template match"),
    "regional_format": ("region_template_match_rate", "Region-conditional match"),
    "relaxed_format": ("relaxed_template_match_rate", "Relaxed template match"),
}
PAPER_TABLES = {"field_format", "field_diversity", "field_format_templates"}
LABELS = {**SUBSET_LABELS, **{key: pretty(key) for key in TEN_M_PROFILE_KEYS}}


class PaperData(LiveFiles):
    """Selected manifests and metric CSVs, verified against the bundle index.

    No full Bundle is loaded. A changed bundle index clears the cache. This
    verifies the selected inputs, not the full report's scientific audit.
    """

    family = "vae"

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = load_config(Path(config)) if not isinstance(config, dict) else config
        super().__init__(Path(data_root or self.config["data_root"]).resolve())
        self._index_stamp = None
        self._hashes = {}

    def begin(self):
        super().begin()
        path = self.root / "bundle.json"
        self._watched.add(path)
        stamp = self.stamp(path)
        if stamp != self._index_stamp:
            index = json.loads(path.read_bytes())
            self._hashes = {
                item["path"]: item["sha256"] for item in index["files"] + index.get("derived_files", [])
            }
            self._cache.clear()
            self._index_stamp = stamp

    @property
    def epochs(self):
        return [stage["epoch"] for stage in self.config["vae"]["stages"]]

    @property
    def subsets(self):
        return self.config["subsets"]

    def _read(self, relative, *, csv=False):
        relative = Path(relative).as_posix()
        if relative not in self._hashes:
            raise DataError(f"Unindexed paper input: {relative}")
        parse = (
            (lambda raw: pd.read_csv(io.BytesIO(raw), float_precision="round_trip")) if csv else json.loads
        )
        return self.read(relative, parse, kind="csv" if csv else "json", expected=self._hashes[relative])

    def table(self, name, epoch, subset):
        if name not in PAPER_TABLES:
            raise DataError(f"Not a paper-mode metric table: {name}")
        if subset not in self.subsets:
            raise DataError(f"Unknown subset {subset!r}; choose from {self.subsets}")
        stage = next((s for s in self.config["vae"]["stages"] if s["epoch"] == epoch), None)
        if stage is None:
            raise DataError(f"Unknown cumulative epoch {epoch}; choose from {self.epochs}")
        directory = Path("vae") / stage["directory"] / subset
        manifest = self._read(directory / "manifest.json")
        if not manifest["checkpoint_sha256"].startswith(stage["checkpoint_prefix"]):
            raise DataError(f"Wrong checkpoint: {directory}")
        frame = self._read(directory / "metrics" / f"{name}.csv", csv=True)
        keys = ["route", "field"] + (["template"] if name.endswith("templates") else [])
        if frame.duplicated(keys).any():
            raise DataError(f"Duplicate paper input identities: {directory}/{name}")
        # Callers cannot mutate the cached source frame through their result.
        return frame.copy()

    def changed(self):
        try:
            return self.stamp(self.root / "bundle.json") != self._index_stamp or super().changed()
        except OSError:
            return True


@lru_cache(maxsize=1)
def _default_data():
    return PaperData()


def _start(data, subsets, epoch):
    data = data or _default_data()
    data.begin()
    subsets = list(subsets if subsets is not None else data.subsets)
    if not subsets or len(subsets) != len(set(subsets)) or set(subsets) - set(data.subsets):
        raise ValueError(f"Select unique subsets from {data.subsets}")
    epoch = data.epochs[-1] if epoch is None else epoch
    if epoch not in data.epochs:
        raise ValueError(f"Select a cumulative epoch from {data.epochs}")
    return data, subsets, epoch


def _fields(frame, fields, default):
    selected = list(default if fields is None else frame.field.unique() if fields == "all" else fields)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(frame.field):
        raise ValueError(f"Select unique fields from {list(frame.field.unique())}")
    return selected


def _rows(frame, route, fields):
    selected = frame.loc[frame.route.eq(route) & frame.field.isin(fields)]
    if len(selected) != len(fields) or selected.field.duplicated().any():
        raise DataError(f"Missing or duplicate fields for route {route}: {fields}")
    return selected.set_index("field").loc[fields]


def _table(data, name, records, caption, parameters, columns):
    return PaperTable.build(data, name, records, caption, parameters, columns, labels=LABELS)


# --- format match ---------------------------------------------------------------

FORMAT_COLUMNS = [
    ("subset", "Subset"),
    ("field", "Field"),
    ("reconstruction_pct", "Recon. %"),
    ("target_pct", "Target %"),
]


def _format_table(name, data=None, *, fields=None, subsets=None, epoch=None, route=MEAN):
    data, subsets, epoch = _start(data, subsets, epoch)
    metric, label = FORMAT_METRICS[name]
    records = []
    for subset in subsets:
        frame = data.table("field_format", epoch, subset)
        fields = _fields(frame, fields, FORMAT_FIELDS)
        predicted, target = _rows(frame, route, fields), _rows(frame, "target", fields)
        for field in fields:
            p, t = predicted.loc[field], target.loc[field]
            records.append(
                {
                    "subset": subset,
                    "field": field,
                    "epoch": epoch,
                    "route": route,
                    "reconstruction_pct": p[metric] * 100 if t[metric] > 0 else np.nan,
                    "target_pct": t[metric] * 100,
                    "available": bool(t[metric] > 0),
                    "reconstruction_values": int(p["values"]),
                    "target_values": int(t["values"]),
                }
            )
    return _table(
        data,
        name,
        records,
        f"{label}, cumulative epoch {epoch}, {route}. Selected fields only. Marks compare reconstruction with the same cohort's target inventory coverage; a zero target means unavailable, not model failure. Shape match is not checksum validity, exact recovery, or unconditional sample quality.",
        {"fields": fields, "subsets": subsets, "epoch": epoch, "route": route},
        FORMAT_COLUMNS,
    )


def _legend(fig, style, subsets, *, show_target=True, location="outside upper center"):
    if not style.legend:
        return
    handles = [
        Line2D(
            [],
            [],
            color=style.colors[s],
            marker=SUBSET_MARKERS[s],
            linestyle="none",
            markersize=style.marker_size,
            label=SUBSET_LABELS[s],
        )
        for s in subsets
    ]
    if show_target:
        handles.append(
            Line2D(
                [],
                [],
                color=GRAY,
                marker="|",
                linestyle="none",
                markersize=style.marker_size + 2,
                label="Target",
            )
        )
    fig.legend(handles=handles, loc=location, ncol=len(handles))


def _paired_dots(
    ax, frame, predicted, target, style, *, rows, subsets, key="field", log=False, show_target=True
):
    """One row per field/template: subset markers against gray target ticks."""
    for index, subset in enumerate(subsets):
        selected = frame.loc[frame.subset.eq(subset)].set_index(key).loc[rows]
        y = np.arange(len(rows)) + (index - (len(subsets) - 1) / 2) * 0.28
        x, reference = selected[predicted].to_numpy(), selected[target].to_numpy()
        good = np.isfinite(x) & np.isfinite(reference)
        valid_x, valid_target = np.isfinite(x), np.isfinite(reference)
        if log and (np.any(x[good] <= 0) or np.any(reference[good] <= 0)):
            raise DataError("A log concentration axis requires positive mode shares")
        if show_target:
            ax.hlines(
                y[good],
                x[good],
                reference[good],
                color=style.colors[subset],
                linewidth=style.linewidth,
                alpha=SHADING_ALPHA,
            )
            # Zero format coverage is unavailable and has no target tick; for
            # truncated template listings one side can be known independently.
            if "available" in selected:
                valid_target &= selected.available.to_numpy(bool)
            ax.plot(
                reference[valid_target],
                y[valid_target],
                "|",
                color=GRAY,
                markersize=style.marker_size + 2,
                markeredgewidth=1,
            )
        ax.plot(
            x[valid_x],
            y[valid_x],
            linestyle="none",
            marker=SUBSET_MARKERS[subset],
            color=style.colors[subset],
            markersize=style.marker_size,
        )
        for missing_y in y[~valid_x]:
            ax.text(
                0.03,
                missing_y,
                "N/A",
                transform=ax.get_yaxis_transform(),
                fontsize=style.font_size - 2,
                color=GRAY,
            )
        if style.annotate:
            for x_value, y_value in zip(x[good], y[good]):
                ax.annotate(
                    f"{x_value:.1f}",
                    (x_value, y_value),
                    xytext=(3, 2),
                    textcoords="offset points",
                    fontsize=style.font_size - 2,
                )
    # Template rows are literal shape strings (D/a/A runs), never prettified.
    ax.set_yticks(range(len(rows)), [style.labels.get(r, pretty(r) if key == "field" else r) for r in rows])
    ax.set_ylim(len(rows) - 0.55, -0.55)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.xaxis.set_minor_formatter(NullFormatter())


def _format_plot(name, data=None, *, style=None, show_target=True, **selection):
    style = style or PaperStyle()
    table = _format_table(name, data, **selection)
    fields, subsets = table.parameters["fields"], table.parameters["subsets"]
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, height=0.9 + 0.31 * len(fields))
        ax = axes[0, 0]
        _paired_dots(
            ax,
            table.data,
            "reconstruction_pct",
            "target_pct",
            style,
            rows=fields,
            subsets=subsets,
            show_target=show_target,
        )
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(style.xlim or (0, 103))
        ax.set_xlabel(FORMAT_METRICS[name][1] + " (%)")
        _legend(fig, style, subsets, show_target=show_target)
    table.parameters["show_target"] = show_target
    return PaperPlot(fig, axes, table, style)


# Selection knobs (fields, subsets, epoch, route) are shared by plot and table;
# plots additionally accept style and show_target.
table_global_format = partial(_format_table, "global_format")
table_regional_format = partial(_format_table, "regional_format")
table_relaxed_format = partial(_format_table, "relaxed_format")
plot_global_format = partial(_format_plot, "global_format")
plot_regional_format = partial(_format_plot, "regional_format")
plot_relaxed_format = partial(_format_plot, "relaxed_format")


# --- whole-value concentration ------------------------------------------------------


def table_mode_concentration(data=None, *, fields=None, subsets=None, epoch=None, route=MEAN):
    data, subsets, epoch = _start(data, subsets, epoch)
    records = []
    for subset in subsets:
        frame = data.table("field_diversity", epoch, subset)
        fields = _fields(frame, fields, MODE_FIELDS)
        predicted, target = _rows(frame, route, fields), _rows(frame, "target", fields)
        for field in fields:
            p, t = predicted.loc[field], target.loc[field]
            records.append(
                {
                    "subset": subset,
                    "field": field,
                    "epoch": epoch,
                    "route": route,
                    "mode_pct": p.top1_share * 100,
                    "target_mode_pct": t.top1_share * 100,
                    "distinct_pct": p.distinct_ratio * 100,
                    "target_distinct_pct": t.distinct_ratio * 100,
                    "reconstruction_values": int(p["values"]),
                    "target_values": int(t["values"]),
                }
            )
    return _table(
        data,
        "mode_concentration",
        records,
        f"Whole-value concentration at cumulative epoch {epoch}, {route}; selected fields: {', '.join(pretty(f) for f in fields)}. Left: most frequent whole value's share (log scale). Right: distinct / observed nonempty values. Target marks use the same cohort. These are reconstructions, not unconditional samples or a privacy test.",
        {"fields": fields, "subsets": subsets, "epoch": epoch, "route": route},
        [
            ("subset", "Subset"),
            ("field", "Field"),
            ("mode_pct", "Mode %"),
            ("target_mode_pct", "Tgt. %"),
            ("distinct_pct", "Distinct %"),
            ("target_distinct_pct", "Tgt. %"),
        ],
    )


def plot_mode_concentration(
    data=None,
    *,
    style=None,
    show_target=True,
    mode_xlim=None,
    distinct_xlim=(0, 103),
    fields=None,
    subsets=None,
    epoch=None,
    route=MEAN,
):
    style = style or PaperStyle(width_pt=480)
    table = table_mode_concentration(data, fields=fields, subsets=subsets, epoch=epoch, route=route)
    fields, subsets = table.parameters["fields"], table.parameters["subsets"]
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, 2, columns=2, height=0.95 + 0.3 * len(fields))
        for ax, predicted, target, log, label in [
            (axes[0, 0], "mode_pct", "target_mode_pct", True, "Most common value (%)"),
            (axes[0, 1], "distinct_pct", "target_distinct_pct", False, "Distinct / observed values (%)"),
        ]:
            _paired_dots(
                ax,
                table.data,
                predicted,
                target,
                style,
                rows=fields,
                subsets=subsets,
                log=log,
                show_target=show_target,
            )
            ax.set_xlabel(label)
        axes[0, 1].set_yticklabels([])
        axes[0, 1].set_xticks([0, 25, 50, 75, 100])
        axes[0, 1].set_xlim(distinct_xlim)
        if mode_xlim or style.xlim:
            axes[0, 0].set_xlim(mode_xlim or style.xlim)
        _legend(
            fig,
            style,
            subsets,
            show_target=show_target,
            location="outside lower center" if style.title else "outside upper center",
        )
    table.parameters.update(show_target=show_target, mode_xlim=mode_xlim, distinct_xlim=distinct_xlim)
    return PaperPlot(fig, axes, table, style)


# --- character-class templates of one field -------------------------------------------


def table_field_templates(
    data=None,
    *,
    field=TEMPLATE_FIELD,
    subsets=None,
    epoch=None,
    epochs=None,
    route=MEAN,
    top_k=3,
    view="concentration",
    templates=None,
):
    """Top-k concentration (default), or exact listed-template comparisons.

    Concentration selects top-k independently per distribution. Template view
    uses explicit templates or a pooled-target top-k list; absent entries remain
    unknown because source CSVs are truncated. No renormalization is performed.
    ``field`` must be an identifier the schema still scores.
    """
    data, subsets, epoch = _start(data, subsets, epoch)
    if field not in TEN_M_IDENTIFIER_FIELDS:
        raise ValueError(f"field must be a scored identifier {list(TEN_M_IDENTIFIER_FIELDS)}; got {field!r}")
    if not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer from 1 to 20 (source listing limit)")
    if view not in {"concentration", "templates"}:
        raise ValueError("view must be concentration or templates")
    if view == "templates" and epochs is not None:
        raise ValueError("Template-detail view uses epoch, not epochs")
    if view == "concentration" and templates is not None:
        raise ValueError("Explicit templates require view='templates'")
    epochs = list(dict.fromkeys([data.epochs[0], epoch])) if epochs is None else list(epochs)
    if not epochs or len(epochs) != len(set(epochs)) or set(epochs) - set(data.epochs):
        raise ValueError(f"Select unique cumulative epochs from {data.epochs}")

    def rows(subset, at_epoch, at_route):
        frame = data.table("field_format_templates", at_epoch, subset)
        selected = frame.loc[frame.field.eq(field) & frame.route.eq(at_route)].sort_values("rank")
        if selected.empty:
            raise DataError(f"Missing {field} templates: {subset}, {at_epoch}, {at_route}")
        return selected

    targets = {subset: rows(subset, epoch, "target") for subset in subsets}
    records = []
    if view == "concentration":
        for subset in subsets:
            for at_route, at_epoch in [("target", epoch), *((route, e) for e in epochs)]:
                frame = targets[subset] if at_route == "target" else rows(subset, at_epoch, at_route)
                selected = frame.head(top_k)
                if list(selected["rank"]) != list(range(1, top_k + 1)):
                    raise DataError(
                        f"Top {top_k} templates are not fully listed: {subset}, {at_epoch}, {at_route}"
                    )
                records.append(
                    {
                        "subset": subset,
                        "epoch": at_epoch,
                        "route": at_route,
                        "distribution": "Target" if at_route == "target" else f"Epoch {at_epoch}",
                        "top_k_mass_pct": float(selected.share.sum() * 100),
                        "templates": " | ".join(selected.template),
                    }
                )
        caption = f"{pretty(field)}: mass in each distribution's own {top_k} most frequent character-class templates. The top {top_k} are selected independently, not a shared inventory; this measures template concentration, not template identity agreement or semantic validity of the field. Percentages use observed values, with no renormalization or gray remainder. Reconstructed routes: {route}; cumulative epochs {epochs}."
        columns = [
            ("subset", "Subset"),
            ("distribution", "Distribution"),
            ("top_k_mass_pct", f"Top {top_k} %"),
        ]
    else:
        if templates is None:
            pooled = pd.concat(targets.values()).groupby("template").share.sum().sort_values(ascending=False)
            templates = list(pooled.head(top_k).index)
        templates = list(templates)
        if not templates or len(templates) != len(set(templates)):
            raise ValueError("Choose a nonempty, unique template list")
        for subset in subsets:
            predicted = rows(subset, epoch, route).set_index("template")
            target = targets[subset].set_index("template")
            for template in templates:
                records.append(
                    {
                        "subset": subset,
                        "template": template,
                        "epoch": epoch,
                        "route": route,
                        "reconstruction_pct": float(predicted.share.get(template, np.nan) * 100),
                        "target_pct": float(target.share.get(template, np.nan) * 100),
                    }
                )
        caption = f"{pretty(field)}: selected character-class template shares at cumulative epoch {epoch}, {route}. Templates are explicit or selected by pooled listed target share. Only the top 20 per distribution were recorded: an unlisted template is unknown, never zero. D/a/A denote digit/lowercase/uppercase runs. Shares are percentages of observed values, not renormalized to the displayed templates. Shape is not semantic validity."
        columns = [
            ("subset", "Subset"),
            ("template", "Template"),
            ("reconstruction_pct", "Recon. %"),
            ("target_pct", "Target %"),
        ]
    return _table(
        data,
        "field_templates",
        records,
        caption,
        {
            "field": field,
            "subsets": subsets,
            "epoch": epoch,
            "epochs": epochs,
            "route": route,
            "top_k": top_k,
            "view": view,
            "templates": templates,
        },
        columns,
    )


def plot_field_templates(data=None, *, style=None, **options):
    view = options.get("view", "concentration")
    style = style or PaperStyle(width_pt=480 if view == "templates" else 230)
    table = table_field_templates(data, **options)
    subsets, parameters = table.parameters["subsets"], table.parameters
    with paper_style(style.dpi), rc(style):
        if view == "templates":
            templates = parameters["templates"]
            fig, axes = grid(style, height=1 + 0.4 * len(templates))
            _paired_dots(
                axes[0, 0],
                table.data,
                "reconstruction_pct",
                "target_pct",
                style,
                rows=templates,
                subsets=subsets,
                key="template",
            )
            _legend(fig, style, subsets)
            axes[0, 0].set_xlabel("Listed template share (%)")
        else:
            fig, axes = grid(style, height=1.05 + 0.48 * len(subsets))
            ax = axes[0, 0]
            distributions = list(table.data.distribution.unique())
            for index, distribution in enumerate(distributions):
                # Target is a gray tick, the requested epoch is blue, earlier epochs are muted.
                is_target, is_final = index == 0, index == len(distributions) - 1
                values = (
                    table.data.loc[table.data.distribution.eq(distribution)].set_index("subset").loc[subsets]
                )
                y = np.arange(len(subsets)) + (index - (len(distributions) - 1) / 2) * min(
                    0.19, 0.7 / len(distributions)
                )
                ax.plot(
                    values.top_k_mass_pct,
                    y,
                    linestyle="none",
                    color=style.colors.get(
                        distribution, GRAY if is_target else BLUE if is_final else "#B0C4DE"
                    ),
                    marker="|" if is_target else "o" if is_final else "s",
                    markersize=style.marker_size + (2 if is_target else 0),
                    label=distribution,
                )
                if style.annotate:
                    for value, y_value in zip(values.top_k_mass_pct, y):
                        ax.annotate(
                            f"{value:.2f}",
                            (value, y_value),
                            xytext=(3, 0),
                            textcoords="offset points",
                            fontsize=style.font_size - 2,
                        )
            ax.set_yticks(range(len(subsets)), [SUBSET_LABELS[s] for s in subsets])
            ax.set_ylim(len(subsets) - 0.55, -0.55)
            ax.set_xlabel(f"Mass in top {parameters['top_k']} templates (%)")
            ax.grid(axis="x")
            ax.tick_params(axis="y", length=0)
            if style.legend:
                fig.legend(loc="outside upper center", ncol=min(3, len(distributions)))
        upper = float(table.data.select_dtypes("number").filter(like="_pct").max().max()) * 1.18
        axes[0, 0].set_xlim(style.xlim or (0, max(1, upper)))
    return PaperPlot(fig, axes, table, style)


NAMES = (*FORMAT_METRICS, "mode_concentration", "field_templates")
PLOTS = {name: globals()[f"plot_{name}"] for name in NAMES}
TABLES = {name: globals()[f"table_{name}"] for name in NAMES}
