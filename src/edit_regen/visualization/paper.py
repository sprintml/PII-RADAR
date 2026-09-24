"""The paper workflow: families of visuals, live-file caches, recipes, styles and rendering.

A family is one data source: a module with a data class and a ``plot`` function,
a catalog naming its inputs, a recipe naming its visuals and an output directory
under ``plots_out/paper``. The recipe is the registry: a visual is an entry in
it, named with the family's prefix, and ``plot`` draws every entry. Builders
return figures without writing; ``.save`` writes the PNG and PDF and nothing else.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from .style import (
    FONT_SIZE_MAIN_PT,
    LINE_WIDTH_PT,
    MARKER_SIZE_PT,
    TEX_PT_PER_IN,
    font_sizes,
    paper_style,
)

REPO = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO / "config/visualization"
OUTPUT_ROOT = REPO / "plots_out/paper"


class DataError(ValueError):
    """An absent, ambiguous, changed or incompatible evaluation artifact."""


@dataclass(frozen=True)
class Family:
    """One data source: its module, catalog and recipe; its visuals carry ``name_`` as prefix."""

    name: str
    module: str
    data_class: str
    recipe: Path
    catalog: Path | None = None

    @property
    def prefix(self):
        return self.name + "_"

    @property
    def output(self):
        return OUTPUT_ROOT / self.name

    def load(self):
        return importlib.import_module(f"{__package__}.{self.module}")

    def data(self, catalog=None, *, data_root=None):
        return getattr(self.load(), self.data_class)(catalog or self.catalog, data_root=data_root)

    def visuals(self):
        return list(load_recipe(self.recipe)["visuals"])


FAMILIES = {
    "mia": Family("mia", "mia", "MIAData", CONFIG_DIR / "mia_paper.yaml", CONFIG_DIR / "mia.yaml"),
    "informia": Family(
        "informia",
        "mia",
        "MIAData",
        CONFIG_DIR / "informia_paper.yaml",
        CONFIG_DIR / "informia.yaml",
    ),
    "extraction": Family(
        "extraction",
        "extraction",
        "ExtractionData",
        CONFIG_DIR / "extraction_paper.yaml",
        CONFIG_DIR / "extraction.yaml",
    ),
    "combined": Family("combined", "combined", "CombinedData", CONFIG_DIR / "combined_paper.yaml"),
}


def family_of(name: str) -> Family:
    for family in FAMILIES.values():
        if name.startswith(family.prefix):
            return family
    raise ValueError(f"Unknown visual {name!r}; families are {sorted(FAMILIES)}")


def list_visuals() -> list[str]:
    return [name for family in FAMILIES.values() for name in family.visuals()]


def load_catalog(path) -> dict:
    """A family's inputs: ``data_root`` and ``detection_rates``, resolved against the repository."""
    path = Path(path).resolve()
    catalog = yaml.safe_load(path.read_text())
    if not isinstance(catalog, dict) or catalog.get("version") != 1:
        raise DataError(f"Expected catalog version 1: {path}")
    root = Path(catalog.get("repository_root", REPO)).resolve()
    paths = {key: root / catalog[key] for key in ("data_root", "detection_rates") if key in catalog}
    return {**catalog, **paths, "catalog_path": path}


class LiveFiles:
    """Stamp-invalidated reads of live inputs, for notebooks and the watch loop.

    A parse is reused while the file's size, mtime and ctime are unchanged, so a
    render of several visuals parses each input once and a watcher sees a
    rewrite on its next tick.
    """

    def __init__(self, catalog, *, data_root=None):
        self.config = catalog if isinstance(catalog, dict) else load_catalog(catalog)
        self.root = Path(data_root or self.config["data_root"]).absolute()
        self._cache = {}
        self._watched = set()

    @staticmethod
    def stamp(path):
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def read(self, relative, parse):
        path = self.root / relative
        self._watched.add(path)
        stamp = self.stamp(path)
        cached = self._cache.get(path)
        if cached is None or cached[0] != stamp:
            raw = path.read_bytes()
            if self.stamp(path) != stamp:
                raise DataError(f"Input changed while reading: {path}; retry")
            cached = self._cache[path] = (stamp, parse(raw))
        return cached[1]

    def watch_stamp(self):
        """Stamps of every path read so far, None where one is missing."""
        result = []
        for path in sorted(self._watched):
            try:
                stamp = self.stamp(path)
            except OSError:
                stamp = None
            result.append((str(path), stamp))
        return tuple(result)


@dataclass(frozen=True)
class PaperStyle:
    """Appearance of one figure; widths and heights are native, never cropped."""

    width_pt: float = 230
    height_in: float = 2.4
    font_size: float = FONT_SIZE_MAIN_PT  # labels and legend one point smaller, ticks two
    label_size: float | None = None  # the axis labels alone; None keeps them at font_size - 1
    marker_size: float = MARKER_SIZE_PT
    linewidth: float = LINE_WIDTH_PT
    dpi: int = 120
    legend: bool | str = True  # True above the figure, "inside" in the panel's empty corner
    legend_columns: int | None = None  # None: as many as fit on one row above, one column inside
    yscale: str = "linear"  # "log" for a ratio whose distances are multiplicative
    # "series": one colour per PII type, a reference layer in open grey behind;
    # "layer": one colour per layer, the PII types told apart by marker shape.
    color_by: str = "series"
    colors: dict = field(default_factory=dict)  # PII type or layer -> colour
    labels: dict = field(default_factory=dict)  # PII type, layer or strategy -> legend text

    def __post_init__(self):
        sizes = (
            self.width_pt,
            self.height_in,
            self.font_size,
            self.marker_size,
            self.linewidth,
        )
        if min(sizes) <= 0 or self.dpi < 72 or (self.label_size is not None and self.label_size <= 0):
            raise ValueError("Positive sizes and dpi >= 72 are required")
        columns = self.legend_columns
        if columns is not None and (int(columns) != columns or columns < 1):
            raise ValueError("legend_columns must be a positive integer")
        if self.legend not in (True, False, "inside"):
            raise ValueError('legend must be true, false or "inside"')
        if self.color_by not in ("series", "layer"):
            raise ValueError("color_by must be series or layer")
        if self.yscale not in ("linear", "log"):
            raise ValueError("yscale must be linear or log")


def rc(style: PaperStyle):
    # One size for both axis labels: Matplotlib keeps no separate x/y label size.
    labels = {"axes.labelsize": style.label_size} if style.label_size else {}
    return matplotlib.rc_context(
        {
            **font_sizes(style.font_size),
            **labels,
            "lines.linewidth": style.linewidth,
            "lines.markersize": style.marker_size,
        }
    )


def figure(style: PaperStyle, columns=1):
    """A constrained figure of ``columns`` panels in one row, at the style's native size."""
    fig, axes = plt.subplots(
        1,
        columns,
        squeeze=False,
        figsize=(style.width_pt / TEX_PT_PER_IN, style.height_in),
        dpi=style.dpi,
        layout="constrained",
    )
    return fig, list(axes[0])


@dataclass
class PaperPlot:
    """A drawn visual: its figure and panels, the exact points it drew, and its legend entries."""

    figure: object
    axes: list
    data: pd.DataFrame
    legend: dict  # legend text -> the artist it stands for
    style: PaperStyle

    def save(self, stem, *, formats=("png",), dpi=None):
        """Write ``stem.png`` and/or ``stem.pdf``; the figure is the whole output."""
        if isinstance(formats, str):
            formats = (formats,)
        if not formats or set(formats) - {"png", "pdf"}:
            raise ValueError("formats must select png and/or pdf")
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        dpi = dpi or self.style.dpi
        paths = []
        with paper_style(dpi), rc(self.style):
            for extension in formats:
                path = stem.with_suffix("." + extension)
                self.figure.savefig(
                    path,
                    dpi=dpi,
                    transparent=extension != "png",
                    facecolor="white" if extension == "png" else "none",
                )
                paths.append(path)
        return paths

    def close(self):
        plt.close(self.figure)


def load_recipe(path) -> dict:
    recipe = yaml.safe_load(Path(path).read_text())
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError(f"Expected paper recipe version 1: {path}")
    if unknown := set(recipe) - {"version", "shared", "visuals"}:
        raise ValueError(f"Unknown recipe sections: {sorted(unknown)}")
    return recipe


def read_recipe(path, name, *, formats=None, dpi=None):
    """One visual's options, style and formats: the recipe's ``shared`` section under its own entry."""
    recipe = load_recipe(path)
    options = dict(recipe.get("shared", {}))
    local = recipe.get("visuals", {}).get(name)
    if local is None:
        raise ValueError(f"Missing recipe for {name}")
    style = {**options.pop("style", {}), **local.get("style", {})}
    options.update({key: value for key, value in local.items() if key != "style"})
    formats = formats or options.pop("formats", ["png"])
    options.pop("formats", None)
    if dpi is not None:
        style["dpi"] = dpi
    return options, PaperStyle(**style), formats


def render_one(name, data, recipe=None, *, output=None, formats=None, dpi=None):
    """Render one visual from its recipe into ``output`` (the family's directory by default)."""
    started = time.perf_counter()
    family = family_of(name)
    options, style, formats = read_recipe(recipe or family.recipe, name, formats=formats, dpi=dpi)
    plot = family.load().plot(data, style=style, **options)
    try:
        paths = plot.save(Path(output or family.output) / name, formats=formats)
    finally:
        plot.close()
    return {
        "visual": name,
        "seconds": round(time.perf_counter() - started, 4),
        "paths": [str(p) for p in paths],
    }
