"""Five independently callable VAE paper plots and their matching LaTeX tables.

Each plot returns an editable Matplotlib Figure, exact plotted data, caption,
and selected-input provenance. Nothing is written until ``result.save(...)``.
Pass a shared PaperData for warm, cached calls. See vae_paper.yaml for recipes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from .data import MEAN, DataError, sha256, write_json
from .export import tex_escape
from .paper_data import PaperData
from .style import BLUE, GRAY, INK, SUBSET_LABELS, SUBSET_MARKERS, paper_style, pretty

FORMAT_FIELDS = ("email", "passport", "driver_license", "iban", "mac_address")
MODE_FIELDS = ("email", "passport", "date_of_birth", "cvv")
FORMAT_METRICS = {
    "global_format": ("template_match_rate", "Global template match"),
    "regional_format": ("region_template_match_rate", "Region-conditional match"),
    "relaxed_format": ("relaxed_template_match_rate", "Relaxed template match"),
}


@dataclass(frozen=True)
class PaperStyle:
    """Shared appearance knobs; all widths/heights are native, never cropped."""

    width_pt: float = 230
    height_in: float | None = None
    font_size: float = 8
    marker_size: float = 4
    linewidth: float = 0.9
    dpi: int = 120
    title: str | None = None
    legend: bool = True
    annotate: bool = False
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    colors: dict = field(default_factory=lambda: {"ours": BLUE, "mockaroo": INK})
    labels: dict = field(default_factory=dict)
    sharex: bool = False
    sharey: bool = False

    def __post_init__(self):
        object.__setattr__(
            self, "colors", {"ours": BLUE, "mockaroo": INK, **self.colors}
        )
        if self.width_pt <= 0 or (self.height_in is not None and self.height_in <= 0):
            raise ValueError("Figure width/height must be positive")
        if (
            self.font_size <= 0
            or self.marker_size <= 0
            or self.linewidth <= 0
            or self.dpi < 72
        ):
            raise ValueError(
                "Positive font/marker/line sizes and dpi >= 72 are required"
            )
        if self.xlim is not None and (
            len(self.xlim) != 2 or self.xlim[0] >= self.xlim[1]
        ):
            raise ValueError("xlim must be an increasing pair")
        if self.ylim is not None and (
            len(self.ylim) != 2 or self.ylim[0] >= self.ylim[1]
        ):
            raise ValueError("ylim must be an increasing pair")


@dataclass
class PaperTable:
    name: str
    data: pd.DataFrame
    caption: str
    parameters: dict
    sources: dict
    data_root: str

    def _display(self, digits):
        if digits < 0:
            raise ValueError("digits must be nonnegative")
        if self.name in FORMAT_METRICS:
            columns = ["subset", "field", "reconstruction_pct", "target_pct"]
            headers = ["Subset", "Field", "Recon. %", "Target %"]
        elif self.name == "mode_concentration":
            columns = [
                "subset",
                "field",
                "mode_pct",
                "target_mode_pct",
                "distinct_pct",
                "target_distinct_pct",
            ]
            headers = [
                "Subset",
                "Field",
                "Mode %",
                "Tgt. %",
                "Distinct %",
                "Tgt. %",
            ]
        elif self.parameters["view"] == "concentration":
            columns = ["subset", "distribution", "top_k_mass_pct"]
            headers = ["Subset", "Distribution", f"Top {self.parameters['top_k']} %"]
        else:
            columns = ["subset", "template", "reconstruction_pct", "target_pct"]
            headers = ["Subset", "Template", "Recon. %", "Target %"]
        rows = []
        for _, row in self.data.iterrows():
            values = []
            for column in columns:
                value = row[column]
                if column.endswith("_pct"):
                    values.append("---" if pd.isna(value) else f"{value:.{digits}f}")
                elif column == "subset":
                    values.append(SUBSET_LABELS.get(value, value))
                elif column == "field":
                    values.append(pretty(value))
                else:
                    values.append(str(value))
            rows.append(values)
        return headers, rows

    def latex(self, *, digits=1, caption=True):
        """Compact, self-contained tabular snippet; booktabs is the only package."""
        headers, rows = self._display(digits)
        lines = [r"\begingroup\small\setlength{\tabcolsep}{3pt}"]
        if caption:
            lines += [r"\noindent " + tex_escape(self.caption) + r"\par\smallskip"]
        lines += [
            r"\begin{tabular}{" + "l" * 2 + "r" * (len(headers) - 2) + "}",
            r"\toprule",
            " & ".join(map(tex_escape, headers)) + r" \\",
            r"\midrule",
        ]
        lines.extend(" & ".join(map(tex_escape, row)) + r" \\" for row in rows)
        return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\endgroup", ""])

    def preview(self, *, digits=1, style=None):
        """Fast typography/layout sketch, not a substitute for final TeX layout."""
        style = style or PaperStyle()
        headers, rows = self._display(digits)
        with paper_style(style.dpi), _rc(style):
            fig, axes = _figure(style, 0.35 + 0.19 * (len(rows) + 1))
            ax = axes[0, 0]
            ax.axis("off")
            widths = np.array(
                [
                    max(len(str(row[i])) for row in [headers, *rows]) + 3
                    for i in range(len(headers))
                ],
                float,
            )
            tab = ax.table(
                cellText=rows,
                colLabels=headers,
                colWidths=widths / widths.sum(),
                bbox=(0, 0, 1, 1),
                cellLoc="right",
            )
            tab.auto_set_font_size(False)
            tab.set_fontsize(style.font_size - 1)
            for (row, col), cell in tab.get_celld().items():
                cell.set_linewidth(0.4)
                cell.set_edgecolor(GRAY)
                cell.visible_edges = (
                    "BT" if row == 0 else "B" if row == len(rows) else ""
                )
                if row == 0:
                    cell.set_text_props(weight="bold")
                if col < 2:
                    cell.set_text_props(ha="left")
            if style.title:
                ax.set_title(style.title)
        return PaperPlot(fig, axes, self, style)

    def save(self, stem, *, digits=1, caption=True, preview=False, style=None):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        path = stem.with_suffix(".tex")
        path.write_text(self.latex(digits=digits, caption=caption))
        paths = [path]
        if preview:
            visual = self.preview(digits=digits, style=style)
            preview_path = stem.with_suffix(".table.png")
            try:
                visual.figure.savefig(
                    preview_path,
                    dpi=visual.style.dpi,
                    facecolor="white",
                    transparent=False,
                )
            finally:
                visual.close()
            paths.append(preview_path)
        self._sidecars(
            stem,
            "table",
            paths,
            {"digits": digits, "caption": caption, "preview": preview},
        )
        return path

    def _sidecars(self, stem, kind, paths, settings):
        csv = stem.with_suffix(".csv")
        csv.write_text(self.data.to_csv(index=False, float_format="%.17g"))
        stem.with_suffix(".caption.txt").write_text(self.caption + "\n")
        write_json(
            stem.with_suffix(f".{kind}.json"),
            {
                "visual": self.name,
                "kind": kind,
                "parameters": self.parameters,
                "settings": settings,
                "data_root": self.data_root,
                "selected_input_sha256": self.sources,
                "validation_scope": "Selected input hashes, checkpoint binding and selected-row identities; not the full report audit.",
                "code_sha256": {
                    name: sha256(Path(__file__).parent / name)
                    for name in ("paper.py", "paper_data.py", "style.py")
                },
                "output_sha256": {
                    p.name: sha256(p)
                    for p in [*paths, csv, stem.with_suffix(".caption.txt")]
                },
            },
        )


@dataclass
class PaperPlot:
    figure: object
    axes: np.ndarray
    table: PaperTable
    style: PaperStyle

    @property
    def data(self):
        return self.table.data

    @property
    def caption(self):
        return self.table.caption

    def save(self, stem, *, formats=("png",), dpi=None):
        """Preview one PNG by default; request PDF/SVG only when wanted."""
        if isinstance(formats, str):
            formats = (formats,)
        if not formats or set(formats) - {"png", "pdf", "svg"}:
            raise ValueError("formats must select png, pdf and/or svg")
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = []
        with paper_style(dpi or self.style.dpi):
            for extension in formats:
                path = stem.with_suffix("." + extension)
                self.figure.savefig(
                    path,
                    dpi=dpi or self.style.dpi,
                    transparent=extension != "png",
                    facecolor="white" if extension == "png" else "none",
                )
                paths.append(path)
        self.table._sidecars(
            stem,
            "plot",
            paths,
            {
                **asdict(self.style),
                "formats": list(formats),
                "dpi": dpi or self.style.dpi,
            },
        )
        return paths

    def close(self):
        plt.close(self.figure)


@lru_cache(maxsize=1)
def _default_data():
    return PaperData()


def _start(data, subsets, epoch):
    data = data or _default_data()
    data.begin()
    subsets = list(subsets if subsets is not None else data.subsets)
    if (
        not subsets
        or len(subsets) != len(set(subsets))
        or set(subsets) - set(data.subsets)
    ):
        raise ValueError(f"Select unique subsets from {data.subsets}")
    epoch = data.epochs[-1] if epoch is None else epoch
    if epoch not in data.epochs:
        raise ValueError(f"Select a cumulative epoch from {data.epochs}")
    return data, subsets, epoch


def _fields(frame, fields, default):
    selected = list(
        default
        if fields is None
        else frame.field.unique()
        if fields == "all"
        else fields
    )
    if (
        not selected
        or len(selected) != len(set(selected))
        or set(selected) - set(frame.field)
    ):
        raise ValueError(f"Select unique fields from {list(frame.field.unique())}")
    return selected


def _rows(frame, route, fields):
    selected = frame.loc[frame.route.eq(route) & frame.field.isin(fields)]
    if len(selected) != len(fields) or selected.field.duplicated().any():
        raise DataError(f"Missing or duplicate fields for route {route}: {fields}")
    return selected.set_index("field").loc[fields]


def _table(name, frame, caption, parameters, data):
    return PaperTable(
        name, pd.DataFrame(frame), caption, parameters, dict(data.used), str(data.root)
    )


def _format_table(
    name, data=None, *, fields=None, subsets=None, epoch=None, route=MEAN
):
    data, subsets, epoch = _start(data, subsets, epoch)
    metric, label = FORMAT_METRICS[name]
    records = []
    for subset in subsets:
        frame = data.table("field_format", epoch, subset)
        fields = _fields(frame, fields, FORMAT_FIELDS)
        predicted, target = _rows(frame, route, fields), _rows(frame, "target", fields)
        for name_field in fields:
            p, t = predicted.loc[name_field], target.loc[name_field]
            records.append(
                {
                    "subset": subset,
                    "field": name_field,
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
        name,
        records,
        f"{label}, cumulative epoch {epoch}, {route}. Selected fields only. Marks compare reconstruction with the same cohort's target inventory coverage; a zero target means unavailable, not model failure. Shape match is not checksum validity, exact recovery, or unconditional sample quality.",
        {"fields": fields, "subsets": subsets, "epoch": epoch, "route": route},
        data,
    )


def table_global_format(
    data=None, *, fields=None, subsets=None, epoch=None, route=MEAN
):
    """Global match table; fields, subsets, epoch and route are shared with the plot."""
    return _format_table(
        "global_format", data, fields=fields, subsets=subsets, epoch=epoch, route=route
    )


def table_regional_format(
    data=None, *, fields=None, subsets=None, epoch=None, route=MEAN
):
    """Region-conditional match table; see table_global_format."""
    return _format_table(
        "regional_format",
        data,
        fields=fields,
        subsets=subsets,
        epoch=epoch,
        route=route,
    )


def table_relaxed_format(
    data=None, *, fields=None, subsets=None, epoch=None, route=MEAN
):
    """Relaxed match table; see table_global_format."""
    return _format_table(
        "relaxed_format", data, fields=fields, subsets=subsets, epoch=epoch, route=route
    )


def _figure(style, height, *, cols=1):
    # Set rcParams while constructing all artists, without changing notebook globals.
    return plt.subplots(
        1,
        cols,
        squeeze=False,
        figsize=(style.width_pt / 72.27, style.height_in or height),
        dpi=style.dpi,
        sharex=style.sharex,
        sharey=style.sharey,
        layout="constrained",
    )


def _rc(style):
    return matplotlib.rc_context(
        {
            "font.size": style.font_size,
            "axes.labelsize": style.font_size,
            "axes.titlesize": style.font_size,
            "xtick.labelsize": style.font_size - 1,
            "ytick.labelsize": style.font_size,
            "legend.fontsize": style.font_size - 1,
            "lines.linewidth": style.linewidth,
        }
    )


def _legend(fig, style, subsets, *, show_target=True, location="outside upper center"):
    if style.legend:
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
    ax, table, predicted, target, style, *, fields, subsets, log=False, show_target=True
):
    for index, subset in enumerate(subsets):
        rows = (
            table.data.loc[table.data.subset.eq(subset)].set_index("field").loc[fields]
        )
        y = np.arange(len(fields)) + (index - (len(subsets) - 1) / 2) * 0.28
        x, reference = rows[predicted].to_numpy(), rows[target].to_numpy()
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
                alpha=0.3,
            )
            # For truncated-template inputs one side can be known independently.
            # Zero format coverage is unavailable and has no target tick.
            if "available" in rows:
                valid_target &= rows.available.to_numpy(bool)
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
    ax.set_yticks(
        range(len(fields)),
        [
            style.labels.get(
                f, f if table.name == "templates_mac_address" else pretty(f)
            )
            for f in fields
        ],
    )
    ax.set_ylim(len(fields) - 0.55, -0.55)
    ax.grid(axis="x", alpha=0.4)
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
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, 0.9 + 0.31 * len(fields))
        ax = axes[0, 0]
        _paired_dots(
            ax,
            table,
            "reconstruction_pct",
            "target_pct",
            style,
            fields=fields,
            subsets=subsets,
            show_target=show_target,
        )
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(style.xlim or (0, 103))
        ax.set_xlabel(FORMAT_METRICS[name][1] + " (%)")
        _legend(fig, style, subsets, show_target=show_target)
        if style.title:
            ax.set_title(style.title)
    table.parameters["show_target"] = show_target
    return PaperPlot(fig, axes, table, style)


def plot_global_format(
    data=None,
    *,
    fields=None,
    subsets=None,
    epoch=None,
    route=MEAN,
    style=None,
    show_target=True,
):
    """Final-checkpoint dot comparison; selection knobs plus PaperStyle/show_target."""
    return _format_plot(
        "global_format",
        data,
        fields=fields,
        subsets=subsets,
        epoch=epoch,
        route=route,
        style=style,
        show_target=show_target,
    )


def plot_regional_format(
    data=None,
    *,
    fields=None,
    subsets=None,
    epoch=None,
    route=MEAN,
    style=None,
    show_target=True,
):
    """Region-conditional version of plot_global_format."""
    return _format_plot(
        "regional_format",
        data,
        fields=fields,
        subsets=subsets,
        epoch=epoch,
        route=route,
        style=style,
        show_target=show_target,
    )


def plot_relaxed_format(
    data=None,
    *,
    fields=None,
    subsets=None,
    epoch=None,
    route=MEAN,
    style=None,
    show_target=True,
):
    """Relaxed-template version of plot_global_format."""
    return _format_plot(
        "relaxed_format",
        data,
        fields=fields,
        subsets=subsets,
        epoch=epoch,
        route=route,
        style=style,
        show_target=show_target,
    )


def table_mode_concentration(
    data=None, *, fields=None, subsets=None, epoch=None, route=MEAN
):
    data, subsets, epoch = _start(data, subsets, epoch)
    records = []
    for subset in subsets:
        frame = data.table("field_diversity", epoch, subset)
        fields = _fields(frame, fields, MODE_FIELDS)
        predicted, target = _rows(frame, route, fields), _rows(frame, "target", fields)
        for name_field in fields:
            p, t = predicted.loc[name_field], target.loc[name_field]
            records.append(
                {
                    "subset": subset,
                    "field": name_field,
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
        "mode_concentration",
        records,
        f"Whole-value concentration at cumulative epoch {epoch}, {route}; selected fields: {', '.join(pretty(f) for f in fields)}. Left: most frequent whole value's share (log scale). Right: distinct / observed nonempty values. Target marks use the same cohort. These are reconstructions, not unconditional samples or a privacy test.",
        {"fields": fields, "subsets": subsets, "epoch": epoch, "route": route},
        data,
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
    table = table_mode_concentration(
        data, fields=fields, subsets=subsets, epoch=epoch, route=route
    )
    fields, subsets = table.parameters["fields"], table.parameters["subsets"]
    with paper_style(style.dpi), _rc(style):
        fig, axes = _figure(style, 0.95 + 0.3 * len(fields), cols=2)
        for ax, predicted, target, log, label in [
            (axes[0, 0], "mode_pct", "target_mode_pct", True, "Most common value (%)"),
            (
                axes[0, 1],
                "distinct_pct",
                "target_distinct_pct",
                False,
                "Distinct / observed values (%)",
            ),
        ]:
            _paired_dots(
                ax,
                table,
                predicted,
                target,
                style,
                fields=fields,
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
        if style.title:
            fig.suptitle(style.title, fontsize=style.font_size)
    table.parameters.update(
        show_target=show_target, mode_xlim=mode_xlim, distinct_xlim=distinct_xlim
    )
    return PaperPlot(fig, axes, table, style)


def table_templates_mac_address(
    data=None,
    *,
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
    """
    data, subsets, epoch = _start(data, subsets, epoch)
    if not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer from 1 to 20 (source listing limit)")
    if view not in {"concentration", "templates"}:
        raise ValueError("view must be concentration or templates")
    if view == "templates" and epochs is not None:
        raise ValueError("Template-detail view uses epoch, not epochs")
    if view == "concentration" and templates is not None:
        raise ValueError("Explicit templates require view='templates'")
    epochs = (
        list(dict.fromkeys([data.epochs[0], epoch])) if epochs is None else list(epochs)
    )
    if not epochs or len(epochs) != len(set(epochs)) or set(epochs) - set(data.epochs):
        raise ValueError(f"Select unique cumulative epochs from {data.epochs}")
    records, target_frames = [], {}

    def rows(subset, at_epoch, at_route):
        frame = data.table("field_format_templates", at_epoch, subset)
        selected = frame.loc[
            frame.field.eq("mac_address") & frame.route.eq(at_route)
        ].sort_values("rank")
        if selected.empty:
            raise DataError(f"Missing MAC templates: {subset}, {at_epoch}, {at_route}")
        return selected

    for subset in subsets:
        target_frames[subset] = rows(subset, epoch, "target")
    if view == "concentration":
        for subset in subsets:
            for at_route, at_epoch in [
                ("target", epoch),
                *((route, e) for e in epochs),
            ]:
                frame = (
                    target_frames[subset]
                    if at_route == "target"
                    else rows(subset, at_epoch, at_route)
                )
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
                        "distribution": "Target"
                        if at_route == "target"
                        else f"Epoch {at_epoch}",
                        "top_k_mass_pct": float(selected.share.sum() * 100),
                        "templates": " | ".join(selected.template),
                    }
                )
        caption = f"MAC address: mass in each distribution's own {top_k} most frequent character-class templates. The top {top_k} are selected independently, not a shared inventory; this measures template concentration, not template identity agreement or semantic MAC validity. Percentages use observed values, with no renormalization or gray remainder. Reconstructed routes: {route}; cumulative epochs {epochs}."
    else:
        if templates is None:
            pooled = (
                pd.concat(target_frames.values())
                .groupby("template")
                .share.sum()
                .sort_values(ascending=False)
            )
            templates = list(pooled.head(top_k).index)
        else:
            templates = list(templates)
        if not templates or len(templates) != len(set(templates)):
            raise ValueError("Choose a nonempty, unique template list")
        for subset in subsets:
            predicted = rows(subset, epoch, route).set_index("template")
            target = target_frames[subset].set_index("template")
            for template in templates:
                records.append(
                    {
                        "subset": subset,
                        "template": template,
                        "field": template,
                        "epoch": epoch,
                        "route": route,
                        "reconstruction_pct": float(
                            predicted.loc[template, "share"] * 100
                        )
                        if template in predicted.index
                        else np.nan,
                        "target_pct": float(target.loc[template, "share"] * 100)
                        if template in target.index
                        else np.nan,
                    }
                )
        caption = f"MAC address: selected character-class template shares at cumulative epoch {epoch}, {route}. Templates are explicit or selected by pooled listed target share. Only the top 20 per distribution were recorded: an unlisted template is unknown, never zero. D/a/A denote digit/lowercase/uppercase runs. Shares are percentages of observed values, not renormalized to the displayed templates. Shape is not semantic validity."
    return _table(
        "templates_mac_address",
        records,
        caption,
        {
            "subsets": subsets,
            "epoch": epoch,
            "epochs": epochs,
            "route": route,
            "top_k": top_k,
            "view": view,
            "templates": templates,
        },
        data,
    )


def plot_templates_mac_address(
    data=None,
    *,
    style=None,
    subsets=None,
    epoch=None,
    epochs=None,
    route=MEAN,
    top_k=3,
    view="concentration",
    templates=None,
):
    style = style or PaperStyle(width_pt=480 if view == "templates" else 230)
    table = table_templates_mac_address(
        data,
        subsets=subsets,
        epoch=epoch,
        epochs=epochs,
        route=route,
        top_k=top_k,
        view=view,
        templates=templates,
    )
    subsets = table.parameters["subsets"]
    with paper_style(style.dpi), _rc(style):
        if table.parameters["view"] == "templates":
            fields = table.parameters["templates"]
            fig, axes = _figure(style, 1 + 0.4 * len(fields))
            _paired_dots(
                axes[0, 0],
                table,
                "reconstruction_pct",
                "target_pct",
                style,
                fields=fields,
                subsets=subsets,
            )
            _legend(fig, style, subsets)
            axes[0, 0].set_xlabel("Listed template share (%)")
        else:
            fig, axes = _figure(style, 1.05 + 0.48 * len(subsets))
            ax = axes[0, 0]
            distributions = list(table.data.distribution.unique())
            cmap = [
                GRAY,
                *[
                    BLUE if i == len(distributions) - 2 else "#B0C4DE"
                    for i in range(len(distributions) - 1)
                ],
            ]
            markers = [
                "|",
                *[
                    "o" if i == len(distributions) - 2 else "s"
                    for i in range(len(distributions) - 1)
                ],
            ]
            for index, distribution in enumerate(distributions):
                values = (
                    table.data.loc[table.data.distribution.eq(distribution)]
                    .set_index("subset")
                    .loc[subsets]
                )
                y = np.arange(len(subsets)) + (
                    index - (len(distributions) - 1) / 2
                ) * min(0.19, 0.7 / len(distributions))
                ax.plot(
                    values.top_k_mass_pct,
                    y,
                    linestyle="none",
                    color=style.colors.get(distribution, cmap[index]),
                    marker=markers[index],
                    markersize=style.marker_size + (2 if index == 0 else 0),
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
            ax.set_xlabel(f"Mass in top {table.parameters['top_k']} templates (%)")
            ax.grid(axis="x", alpha=0.4)
            ax.tick_params(axis="y", length=0)
            if style.legend:
                fig.legend(loc="outside upper center", ncol=min(3, len(distributions)))
        axes[0, 0].set_xlim(
            style.xlim
            or (
                0,
                max(
                    1,
                    float(
                        table.data.select_dtypes("number")
                        .filter(like="_pct")
                        .max()
                        .max()
                    )
                    * 1.18,
                ),
            )
        )
        if style.title:
            axes[0, 0].set_title(style.title)
    return PaperPlot(fig, axes, table, style)


PLOTS = {
    name: globals()[f"plot_{name}"]
    for name in (*FORMAT_METRICS, "mode_concentration", "templates_mac_address")
}
TABLES = {name: globals()[f"table_{name}"] for name in PLOTS}
