"""The paper workflow: families found from their recipes, the kinds a reader draws, and rendering.

A family is a recipe file, ``config/visualization/<family>_paper.yaml``. Its
``reader`` names the module of this package that reads and draws its data (a
``Reader`` class and a ``plot`` function), ``data_root`` the directory it
reads, and ``visuals`` the family's visuals, each named with the family's
prefix and drawn from its own options over the ``shared`` ones. Adding a figure
is adding an entry; adding a family is adding a file. Nothing is written until
``PaperPlot.save``.
"""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .data import DETECTION_RATES, REPO
from .panels import bar_rows, tex_table
from .style import PaperStyle

CONFIG_DIR = REPO / "config/visualization"
OUTPUT_ROOT = REPO / "plots_out/paper"
RECIPE_SUFFIX = "_paper"
FORMATS = ("png", "pdf", "tex")
SECTIONS = ("version", "reader", "data_root", "detection_rates", "shared", "visuals")


def load_recipe(path) -> dict:
    recipe = yaml.safe_load(Path(path).read_text())
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError(f"Expected paper recipe version 1: {path}")
    if unknown := set(recipe) - set(SECTIONS):
        raise ValueError(f"Unknown recipe sections: {sorted(unknown)}")
    if "reader" not in recipe:
        raise ValueError(f"A recipe names its reader: {path}")
    return recipe


@dataclass(frozen=True)
class Family:
    """One recipe: its reader, its data and its visuals, written to ``plots_out/paper/<name>``."""

    recipe: Path

    @property
    def name(self):
        return Path(self.recipe).stem.removesuffix(RECIPE_SUFFIX)

    @property
    def output(self):
        return OUTPUT_ROOT / self.name

    @property
    def reader(self):
        return load_recipe(self.recipe)["reader"]

    def module(self):
        return importlib.import_module(f"{__package__}.{self.reader}")

    def data(self, data_root=None):
        """The family's warm reader, shared by every family that reads the same directory."""
        recipe = load_recipe(self.recipe)
        root = data_root or recipe.get("data_root")
        rates = REPO / recipe.get("detection_rates", DETECTION_RATES)
        return _reader(recipe["reader"], root and (REPO / root).resolve(), rates.resolve())

    def visuals(self):
        return list(load_recipe(self.recipe)["visuals"])

    def options(self, name, *, formats=None, dpi=None):
        """One visual's options, style and formats: its own entry over the recipe's ``shared`` section."""
        recipe = copy.deepcopy(load_recipe(self.recipe))
        local = recipe["visuals"].get(name)
        if local is None:
            raise ValueError(f"{self.recipe} has no visual {name}")
        options = recipe.get("shared", {})
        style = {**options.pop("style", {}), **local.pop("style", {})}
        options.update(local)
        formats = formats or options.pop("formats", ["png"])
        options.pop("formats", None)
        if dpi is not None:
            style["dpi"] = dpi
        return options, PaperStyle(**style), formats

    def render(self, name, data=None, *, output=None, formats=None, dpi=None):
        """Draw one visual and write it to ``output`` (the family's directory by default)."""
        started = time.perf_counter()
        options, style, formats = self.options(name, formats=formats, dpi=dpi)
        label = options.pop("tex_label", None)
        plot = self.module().plot(self.data() if data is None else data, style=style, **options)
        try:
            paths = plot.save(Path(output or self.output) / name, formats=formats, label=label)
        finally:
            plot.close()
        return {"visual": name, "seconds": round(time.perf_counter() - started, 4), "paths": [str(p) for p in paths]}


@functools.cache
def _reader(reader, root, rates):
    module = importlib.import_module(f"{__package__}.{reader}")
    return module.Reader() if root is None else module.Reader(root, detection_rates=rates)


def families(directory=None) -> dict[str, Family]:
    """Every recipe in ``directory`` (``CONFIG_DIR``), by name; combined rows last, as they draw the others."""
    paths = sorted(Path(directory or CONFIG_DIR).glob(f"*{RECIPE_SUFFIX}.yaml"))
    found = sorted((Family(path) for path in paths), key=lambda family: family.reader == "combined")
    return {family.name: family for family in found}


def visual_index(directory=None) -> dict[str, Family]:
    """Every visual, in render order, and the family it belongs to."""
    index = {}
    for family in families(directory).values():
        for name in family.visuals():
            if name in index:
                raise ValueError(f"{name} is a visual of both {index[name].name} and {family.name}")
            index[name] = family
    return index


def family_of(name) -> Family:
    family = visual_index().get(name)
    if family is None:
        raise ValueError(f"Unknown visual {name!r}; see --list-visuals")
    return family


@dataclass(frozen=True)
class Kind:
    """One kind of visual a reader draws: the frame ``build(data, ...)`` gives, drawn by ``draw(ax, frame, style, ...)``.

    ``ylabel`` may name ``{half}``, the attack half drawn; ``fixed`` are drawer
    options the kind sets itself; a ``table`` kind's bars are also a table.
    """

    build: Callable
    draw: Callable
    ylabel: str
    fixed: dict = field(default_factory=dict)
    table: bool = False


def plot_kind(kinds, data, *, kind="relation", style=None, ax=None, **options):
    """Draw one visual of a reader's ``kinds``, into ``ax`` or a figure of its own.

    Each option goes to whichever of the kind's build and draw functions names
    it. One that only another kind takes is left out, since ``shared`` options
    reach every visual of a recipe; one no kind takes is an error.
    """
    if kind not in kinds:
        raise ValueError(f"kind must be one of {sorted(kinds)}")
    if not np.isfinite(options.get("error_scale", 0)) or options.get("error_scale", 0) < 0:
        raise ValueError("error_scale must be finite and nonnegative")
    spec = kinds[kind]
    if unknown := set(options) - set().union(*(_keywords(k.build) | _keywords(k.draw) for k in kinds.values())):
        raise ValueError(f"No kind takes {sorted(unknown)}")
    build = {key: value for key, value in options.items() if key in _keywords(spec.build)}
    draw = {key: value for key, value in options.items() if key in _keywords(spec.draw) and key not in build}
    style = style or PaperStyle()
    frame = spec.build(data, **build)
    ylabel = spec.ylabel.format(half=str(options.get("half", "")).title())
    with style.rc():
        if ax is None:
            _, (ax,) = style.figure()
        entries = spec.draw(ax, frame, style, ylabel=ylabel, **draw, **spec.fixed)
    scale = {key: draw[key] for key in ("error_scale",) if key in draw}
    table = [(ylabel, bar_rows(frame, style, **scale))] if spec.table else []
    return PaperPlot(ax.figure, [ax], frame, entries, style, table)


def _keywords(function):
    """The options a build or draw function names; its ylabel is the kind's."""
    parameters = inspect.signature(function).parameters.values()
    return {p.name for p in parameters if p.kind is p.KEYWORD_ONLY} - {"ylabel"}


@dataclass
class PaperPlot:
    """A drawn visual: its figure and panels, the exact frame it drew, and its legend entries."""

    figure: object
    axes: list
    data: pd.DataFrame
    legend: dict  # legend text -> the artist it stands for
    style: PaperStyle
    # (panel title, its bar rows) per panel, for figures whose values are also a table.
    table: list = field(default_factory=list)

    def save(self, stem, *, formats=("png",), dpi=None, label=None):
        """Write ``stem.png`` and/or ``stem.pdf``, and ``stem.tex`` for a figure that is also a table.

        The table is labelled ``tab:<label>``, the stem's name by default.
        """
        if isinstance(formats, str):
            formats = (formats,)
        if not formats or set(formats) - set(FORMATS):
            raise ValueError("formats must select png, pdf and/or tex")
        if "tex" in formats and not self.table:
            raise ValueError("Only bar figures have a table to write as tex")
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        dpi = dpi or self.style.dpi
        paths = []
        if "tex" in formats:
            path = stem.with_suffix(".tex")
            path.write_text(tex_table(self.table, label=label or stem.name))
            paths.append(path)
        with self.style.rc():
            for extension in [f for f in formats if f != "tex"]:
                path = stem.with_suffix("." + extension)
                png = extension == "png"
                self.figure.savefig(path, dpi=dpi, transparent=not png, facecolor="white" if png else "none")
                paths.append(path)
        return paths

    def close(self):
        plt.close(self.figure)
