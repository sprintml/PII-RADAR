"""Single-visual paper workflow: editable figures, matching tables, recipes, watch loop.

A visual is a ``plot_NAME``/``table_NAME`` pair in a family module: ``paper_vae``
reads the verified VAE snapshot, ``mia`` reads live MIA outputs and ``paper_ddim``
reads live DDIM runs. Builders return objects without writing anything;
``.save(...)`` writes only what was requested.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from .data import REPO, DataError, sha256, write_json
from .export import tex_escape
from .style import (
    BLUE,
    FONT_SIZE_MAIN_PT,
    GRAY,
    INK,
    LINE_WIDTH_PT,
    MARKER_SIZE_PT,
    SHADING_ALPHA,
    font_sizes,
    paper_style,
    pretty,
)

CONFIG_DIR = REPO / "config/visualization"


@dataclass(frozen=True)
class Family:
    """A data source with its own catalog, recipe file, data class and output directory."""

    name: str
    prefix: str
    module: str
    data_class: str
    config: Path
    recipe: Path
    scope: str
    code: tuple[str, ...]
    plot_only: frozenset = frozenset()

    def load(self):
        return importlib.import_module(f"{__package__}.{self.module}")

    def load_config(self, path=None) -> dict:
        return self.load().load_config(Path(path or self.config))

    def data(self, config):
        return getattr(self.load(), self.data_class)(config)

    @property
    def output(self) -> Path:
        return Path("paper") / self.name


FAMILIES = {
    "vae": Family(
        "vae",
        "",
        "paper_vae",
        "PaperData",
        CONFIG_DIR / "paper.yaml",
        CONFIG_DIR / "vae_paper.yaml",
        "Selected input hashes, checkpoint binding and selected-row identities; not the full report audit.",
        ("paper.py", "paper_vae.py", "style.py"),
        frozenset({"show_target", "mode_xlim", "distinct_xlim"}),
    ),
    "mia": Family(
        "mia",
        "mia_",
        "mia",
        "MIAData",
        CONFIG_DIR / "mia.yaml",
        CONFIG_DIR / "mia_paper.yaml",
        "Processed input schemas, reference/resample identities and selected live-file hashes; no inference or checkpoint audit.",
        ("paper.py", "mia.py", "mia_data.py", "style.py"),
    ),
    "ddim": Family(
        "ddim",
        "ddim_",
        "paper_ddim",
        "DDIMData",
        CONFIG_DIR / "ddim.yaml",
        CONFIG_DIR / "ddim_paper.yaml",
        "Live-file hashes and the evaluation-to-summary checkpoint binding of the selected runs; no inference or bundle audit.",
        ("paper.py", "paper_ddim.py", "style.py"),
        frozenset({"columns", "logy", "percent"}),
    ),
}


def family_of(name: str) -> Family:
    """The family whose visual-name prefix matches; unprefixed names are VAE visuals."""
    return next((f for f in FAMILIES.values() if f.prefix and name.startswith(f.prefix)), FAMILIES["vae"])


def list_visuals() -> list[str]:
    return [name for family in FAMILIES.values() for name in family.load().PLOTS]


class LiveFiles:
    """Stamp-invalidated reads of live inputs, recording the hash of every file a visual used.

    Reuse one instance in a notebook or watcher. A cached parse is reused while
    the file's size/mtime/ctime are unchanged; ``used`` holds the SHA-256 of each
    input read since ``begin()``, which every table records as its provenance.
    """

    family = ""

    def __init__(self, root):
        self.root = Path(root)
        self.used = {}
        self.reads = {}
        self._cache = {}
        self._watched = set()

    @staticmethod
    def stamp(path):
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def begin(self):
        """Start a visual's dependency record."""
        self.used = {}

    def read(self, relative, parse, *, kind="json", expected=None):
        path = self.root / relative
        self._watched.add(path)
        key = path, kind
        stamp = self.stamp(path)
        cached = self._cache.get(key)
        if cached is None or cached[0] != stamp:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if expected is not None and digest != expected:
                raise DataError(f"Snapshot integrity check failed: {path}; collect --refresh explicitly")
            if self.stamp(path) != stamp:
                raise DataError(f"Input changed while reading: {path}; retry")
            cached = self._cache[key] = (stamp, digest, parse(raw))
            counter = kind.split(":")[0]
            self.reads[counter] = self.reads.get(counter, 0) + 1
        name = path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else str(path)
        self.used[name] = cached[1]
        return cached[2]

    @property
    def csv_reads(self):
        return self.reads.get("csv", 0)

    @property
    def pickle_reads(self):
        return self.reads.get("pickle", 0)

    def changed(self):
        """Cheap watcher check: has any cached input's stamp moved?"""
        try:
            return any(self.stamp(path) != entry[0] for (path, _), entry in self._cache.items())
        except OSError:
            return True

    def extra_watched(self):
        return set()

    def watch_stamp(self):
        """Stamps of every watched path, including files that failed to read."""
        result = []
        for path in sorted(self._watched | self.extra_watched()):
            try:
                stamp = self.stamp(path)
            except OSError:
                stamp = None
            result.append((str(path), stamp))
        return tuple(result)


@dataclass(frozen=True)
class PaperStyle:
    """Shared appearance knobs; all widths/heights are native, never cropped."""

    width_pt: float = 230
    height_in: float | None = None
    font_size: float = FONT_SIZE_MAIN_PT  # plot_utils hierarchy: labels one point smaller, ticks two
    marker_size: float = MARKER_SIZE_PT
    linewidth: float = LINE_WIDTH_PT
    dpi: int = 120
    title: str | None = None
    legend: bool = True
    annotate: bool = False
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    colors: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    sharex: bool = False
    sharey: bool = False

    def __post_init__(self):
        object.__setattr__(self, "colors", {"ours": BLUE, "mockaroo": INK, **self.colors})
        if self.width_pt <= 0 or (self.height_in is not None and self.height_in <= 0):
            raise ValueError("Figure width/height must be positive")
        if min(self.font_size, self.marker_size, self.linewidth) <= 0 or self.dpi < 72:
            raise ValueError("Positive font/marker/line sizes and dpi >= 72 are required")
        for name in ("xlim", "ylim"):
            limits = getattr(self, name)
            if limits is not None and (len(limits) != 2 or limits[0] >= limits[1]):
                raise ValueError(f"{name} must be an increasing pair")


def rc(style: PaperStyle):
    return matplotlib.rc_context(
        {
            **font_sizes(style.font_size),
            "lines.linewidth": style.linewidth,
            "lines.markersize": style.marker_size,
        }
    )


def grid(style: PaperStyle, count=1, *, columns=1, height=2.5):
    """Figure with ``count`` panels wrapped into ``columns``; unused panels are hidden."""
    if int(columns) != columns or columns <= 0:
        raise ValueError("columns must be a positive integer")
    columns = min(count, int(columns))
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(style.width_pt / 72.27, style.height_in or height * rows),
        dpi=style.dpi,
        sharex=style.sharex,
        sharey=style.sharey,
        layout="constrained",
    )
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    if style.title:
        fig.suptitle(style.title)
    return fig, axes


def series_legend(fig, style, entries, *, reference_label=None, location="outside upper center", lines=False):
    """Figure legend of series markers (or lines), plus a gray tick for the reference when it is named."""
    if not style.legend:
        return
    handles = [
        Line2D(
            [],
            [],
            color=color,
            marker="" if lines else marker,
            linestyle="-" if lines else "none",
            markersize=style.marker_size,
            label=label,
        )
        for label, (color, marker) in entries.items()
    ]
    if reference_label:
        handles.append(
            Line2D(
                [],
                [],
                color=GRAY,
                marker="|",
                linestyle="none",
                markersize=style.marker_size + 2,
                label=reference_label,
            )
        )
    fig.legend(handles=handles, loc=location, ncol=len(handles))


def dot_rows(
    ax,
    frame,
    value,
    reference,
    style,
    *,
    rows,
    series,
    key="field",
    series_key="subset",
    row_label=None,
    log=False,
    show_reference=True,
    fmt=".1f",
):
    """One row per category: series markers against gray reference ticks.

    ``series`` maps each series name, in legend order, to its (color, marker), and
    ``frame`` holds one record per series and row (``series_key``/``key`` columns) with
    the ``value`` and ``reference`` columns (``reference=None`` for a quantity with no
    reference). A missing value is written as N/A rather than drawn, a missing
    reference has no tick, and an optional boolean ``available``
    column hides the tick where the reference is undefined (zero inventory coverage,
    truncated listings). Rows named ``field`` are prettified; other keys (templates,
    metric names) are literal unless ``row_label`` says otherwise.
    """
    if row_label is None:
        row_label = pretty if key == "field" else str
    for index, (name, (color, marker)) in enumerate(series.items()):
        selected = frame.loc[frame[series_key].eq(name)].set_index(key).loc[rows]
        y = np.arange(len(rows)) + (index - (len(series) - 1) / 2) * 0.28
        x = selected[value].to_numpy(float)
        target = selected[reference].to_numpy(float) if reference else np.full(len(rows), np.nan)
        good = np.isfinite(x) & np.isfinite(target)
        valid_x, valid_target = np.isfinite(x), np.isfinite(target)
        if log and (np.any(x[valid_x] <= 0) or np.any(target[valid_target] <= 0)):
            raise DataError("A log axis requires positive values")
        if show_reference:
            ax.hlines(y[good], x[good], target[good], color=color, linewidth=style.linewidth, alpha=SHADING_ALPHA)
            if "available" in selected:
                valid_target &= selected.available.to_numpy(bool)
            ax.plot(
                target[valid_target],
                y[valid_target],
                "|",
                color=GRAY,
                markersize=style.marker_size + 2,
                markeredgewidth=1,
            )
        ax.plot(x[valid_x], y[valid_x], linestyle="none", marker=marker, color=color, markersize=style.marker_size)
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
            for x_value, y_value in zip(x[valid_x], y[valid_x]):
                ax.annotate(
                    format(x_value, fmt),
                    (x_value, y_value),
                    xytext=(3, 2),
                    textcoords="offset points",
                    fontsize=style.font_size - 2,
                )
    ax.set_yticks(range(len(rows)), [style.labels.get(r, row_label(r)) for r in rows])
    ax.set_ylim(len(rows) - 0.55, -0.55)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.xaxis.set_minor_formatter(NullFormatter())


@dataclass
class PaperTable:
    """Exact selected data, caption, parameters and input provenance of one visual."""

    name: str
    data: pd.DataFrame
    caption: str
    parameters: dict
    columns: list  # (column, header) pairs shown in LaTeX and the preview
    sources: dict  # input path -> sha256
    data_root: str
    family: str
    labels: dict = field(default_factory=dict)  # display names for categorical cells
    extra: dict = field(default_factory=dict)  # suffix -> DataFrame written beside the CSV

    @classmethod
    def build(cls, data, name, frame, caption, parameters, columns, **kwargs):
        return cls(
            name,
            pd.DataFrame(frame),
            caption,
            parameters,
            list(columns),
            dict(data.used),
            str(data.root),
            data.family,
            **kwargs,
        )

    def _display(self, digits):
        if digits < 0:
            raise ValueError("digits must be nonnegative")
        rows = []
        for record in self.data[[column for column, _ in self.columns]].itertuples(index=False):
            cells = []
            for value in record:
                if isinstance(value, (float, np.floating)):
                    cells.append("N/A" if np.isnan(value) else f"{value:.{digits}f}")
                elif value is None:
                    cells.append("N/A")
                else:
                    cells.append(self.labels.get(str(value), str(value)))
            rows.append(cells)
        return [header for _, header in self.columns], rows

    def latex(self, *, digits=1, caption=True):
        """Compact, self-contained tabular snippet; booktabs is the only package."""
        headers, rows = self._display(digits)
        lines = [r"\begingroup\small\setlength{\tabcolsep}{3pt}"]
        if caption:
            lines.append(r"\noindent " + tex_escape(self.caption) + r"\par\smallskip")
        lines += [
            r"\begin{tabular}{" + "ll" + "r" * (len(headers) - 2) + "}",
            r"\toprule",
            " & ".join(map(tex_escape, headers)) + r" \\",
            r"\midrule",
            *(" & ".join(map(tex_escape, row)) + r" \\" for row in rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\endgroup",
            "",
        ]
        return "\n".join(lines)

    def preview(self, *, digits=1, style=None):
        """Fast typography/layout sketch, not a substitute for final TeX layout."""
        style = style or PaperStyle(width_pt=480)
        headers, rows = self._display(digits)
        # A plot's compact height must not squeeze dozens of table rows together.
        height = max(style.height_in or 0, 0.35 + 0.19 * (len(rows) + 1))
        with paper_style(style.dpi), rc(style):
            fig, axes = grid(replace(style, height_in=height))
            ax = axes[0, 0]
            ax.axis("off")
            widths = np.array(
                [max(len(str(row[i])) for row in [headers, *rows]) + 3 for i in range(len(headers))],
                float,
            )
            table = ax.table(
                cellText=rows,
                colLabels=headers,
                colWidths=widths / widths.sum(),
                bbox=(0, 0, 1, 1),
                cellLoc="right",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(style.font_size - 1)
            for (row, col), cell in table.get_celld().items():
                cell.set_linewidth(0.4)
                cell.set_edgecolor(GRAY)
                cell.visible_edges = "BT" if row == 0 else "B" if row == len(rows) else ""
                if row == 0:
                    cell.set_text_props(weight="bold")
                if col < 2:
                    cell.set_text_props(ha="left")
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
                    preview_path, dpi=visual.style.dpi, facecolor="white", transparent=False
                )
            finally:
                visual.close()
            paths.append(preview_path)
        self._sidecars(stem, "table", paths, {"digits": digits, "caption": caption, "preview": preview})
        return path

    def _sidecars(self, stem, kind, paths, settings):
        """Exact CSV, caption, and a JSON record binding inputs, code and outputs."""
        written = [stem.with_suffix(".csv"), stem.with_suffix(".caption.txt")]
        written[0].write_text(self.data.to_csv(index=False, float_format="%.17g"))
        written[1].write_text(self.caption + "\n")
        for suffix, frame in self.extra.items():
            written.append(stem.with_suffix(suffix))
            written[-1].write_text(frame.to_csv(index=False, float_format="%.17g"))
        family = FAMILIES[self.family]
        write_json(
            stem.with_suffix(f".{kind}.json"),
            {
                "visual": self.name,
                "kind": kind,
                "parameters": self.parameters,
                "settings": settings,
                "data_root": self.data_root,
                "selected_input_sha256": self.sources,
                "validation_scope": family.scope,
                "code_sha256": {name: sha256(Path(__file__).parent / name) for name in family.code},
                "output_sha256": {p.name: sha256(p) for p in [*paths, *written]},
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
        dpi = dpi or self.style.dpi
        paths = []
        with paper_style(dpi):
            for extension in formats:
                path = stem.with_suffix("." + extension)
                self.figure.savefig(
                    path,
                    dpi=dpi,
                    transparent=extension != "png",
                    facecolor="white" if extension == "png" else "none",
                )
                paths.append(path)
        self.table._sidecars(
            stem, "plot", paths, {**asdict(self.style), "formats": list(formats), "dpi": dpi}
        )
        return paths

    def close(self):
        plt.close(self.figure)


def read_recipe(path, name, *, kind=None, formats=None, dpi=None):
    recipe = yaml.safe_load(Path(path).read_text())
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError("Expected paper recipe version: 1")
    if unknown := set(recipe) - {"version", "shared", "visuals"}:
        raise ValueError(f"Unknown recipe sections: {sorted(unknown)}")
    options = dict(recipe.get("shared", {}))
    local = recipe.get("visuals", {}).get(name)
    if local is None:
        raise ValueError(f"Missing recipe for {name}")
    style = {**options.pop("style", {}), **local.get("style", {})}
    options.update({key: value for key, value in local.items() if key != "style"})
    kind = kind or options.pop("kind", "plot")
    options.pop("kind", None)
    formats = formats or options.pop("formats", ["png"])
    options.pop("formats", None)
    digits = options.pop("digits", 1)
    if dpi is not None:
        style["dpi"] = dpi
    if kind not in {"plot", "table", "both"}:
        raise ValueError("kind must be plot, table or both")
    return options, PaperStyle(**style), kind, formats, digits


def render_one(name, data, recipe=None, *, output=None, kind=None, formats=None, dpi=None):
    """Render one visual from its recipe; returns elapsed time, cache reads and paths."""
    started, reads_before = time.perf_counter(), (data.csv_reads, sum(data.reads.values()))
    family = family_of(name)
    module = family.load()
    if name not in module.PLOTS:
        raise ValueError(f"Unknown visual {name!r}; choose from {list_visuals()}")
    options, style, kind, formats, digits = read_recipe(
        recipe or family.recipe, name, kind=kind, formats=formats, dpi=dpi
    )
    stem = Path(output or Path(data.config["output_root"]) / family.output) / name
    plot = None
    try:
        if kind in {"plot", "both"}:
            plot = module.PLOTS[name](data, style=style, **options)
            paths = plot.save(stem, formats=formats)
            table = plot.table
        else:
            # Appearance-only options need not construct a Figure for a table.
            options = {k: v for k, v in options.items() if k not in family.plot_only}
            table = module.TABLES[name](data, **options)
            paths = []
        if kind in {"table", "both"}:
            paths.append(table.save(stem, digits=digits, preview=True, style=style))
            paths.append(stem.with_suffix(".table.png"))
    finally:
        if plot is not None:
            plot.close()
    return {
        "visual": name,
        "kind": kind,
        "seconds": round(time.perf_counter() - started, 4),
        "csv_reads": data.csv_reads - reads_before[0],
        "reads": sum(data.reads.values()) - reads_before[1],
        "paths": [str(path) for path in paths],
    }


def run(args):
    """CLI entry for ``paper``: one-shot render, ``--watch`` loop, or ``--list-visuals``."""
    if args.list_visuals:
        print("\n".join(list_visuals()))
        return
    if not args.visual:
        raise ValueError("paper mode requires --visual NAME (or --list-visuals)")
    family = family_of(args.visual)
    config = family.load_config(args.config)
    if args.data_root:
        config["data_root"] = args.data_root.resolve()
    if args.output:
        config["output_root"] = args.output.resolve()
    data = family.data(config)
    recipe = Path(args.recipe or family.recipe)
    output = config["output_root"] if args.output else config["output_root"] / family.output

    def render():
        result = render_one(
            args.visual, data, recipe, output=output, kind=args.kind, formats=args.formats, dpi=args.dpi
        )
        print(json.dumps(result), flush=True)

    if not args.watch:
        render()
        return
    print(f"Watching {recipe}; save to rerender only {args.visual}. Ctrl-C stops.", flush=True)

    def state():
        try:
            stamp = LiveFiles.stamp(recipe)
        except OSError:
            stamp = None
        return stamp, data.watch_stamp()

    previous = None
    try:
        while True:
            # Record what triggered this render before running it, so a save that
            # lands mid-render is seen on the next tick instead of being swallowed.
            current = state()
            if current != previous:
                previous = current
                try:
                    render()
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
                    # Keep the last successful preview; a partial YAML save is not fatal.
                    print(f"Preview unchanged: {exc}", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped watching.", flush=True)
