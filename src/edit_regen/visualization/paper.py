"""The paper workflow: the figures and the panels they are made of, the kinds a reader draws, and rendering.

``config/visualization/figures.yaml`` lists the paper's figures under the names
the paper includes them by; each is a panel or a row of panels. A panel family
is a recipe ``config/visualization/panels/<family>.yaml``: its ``reader`` names
the module of this package that reads and draws its data (a ``Reader`` class
and a ``plot`` function), ``data_root`` the directory it reads, and ``visuals``
its panels, each drawn from its own options over the ``shared`` ones. A figure
is written to ``outputs/plots/paper/<name>``, a panel previewed on its own to
``outputs/plots/paper/panels/<name>``, both as PNG and PDF. Nothing is written until
``PaperPlot.save``.
"""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .data import DETECTION_RATES, REPO
from .style import PaperStyle

CONFIG_DIR = REPO / "config/visualization"
FIGURES = "figures.yaml"
OUTPUT_ROOT = REPO / "outputs/plots/paper"
FORMATS = ("png", "pdf")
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
    """One recipe: its reader, its data and its visuals (figures or panels)."""

    recipe: Path

    @property
    def name(self):
        return Path(self.recipe).stem

    @property
    def output(self):
        return OUTPUT_ROOT if Path(self.recipe).name == FIGURES else OUTPUT_ROOT / "panels"

    @property
    def reader(self):
        return load_recipe(self.recipe)["reader"]

    def module(self):
        return importlib.import_module(f"{__package__}.{self.reader}")

    def data(self):
        """The family's warm reader, shared by every family that reads the same directory."""
        recipe = load_recipe(self.recipe)
        root = recipe.get("data_root")
        rates = REPO / recipe.get("detection_rates", DETECTION_RATES)
        return _reader(recipe["reader"], root and (REPO / root).resolve(), rates.resolve())

    def visuals(self):
        return list(load_recipe(self.recipe)["visuals"])

    def options(self, name, *, dpi=None):
        """One visual's options and style: its own entry over the recipe's ``shared`` section."""
        recipe = copy.deepcopy(load_recipe(self.recipe))
        local = recipe["visuals"].get(name)
        if local is None:
            raise ValueError(f"{self.recipe} has no visual {name}")
        options = recipe.get("shared", {})
        style = {**options.pop("style", {}), **local.pop("style", {})}
        options.update(local)
        if dpi is not None:
            style["dpi"] = dpi
        return options, PaperStyle(**style)

    def render(self, name, data=None, *, output=None, dpi=None):
        """Draw one visual and write its PNG and PDF to ``output`` (the family's directory by default)."""
        started = time.perf_counter()
        options, style = self.options(name, dpi=dpi)
        plot = self.module().plot(self.data() if data is None else data, style=style, **options)
        try:
            paths = plot.save(Path(output or self.output) / name)
        finally:
            plot.close()
        return {"visual": name, "seconds": round(time.perf_counter() - started, 4), "paths": [str(p) for p in paths]}


@functools.cache
def _reader(reader, root, rates):
    module = importlib.import_module(f"{__package__}.{reader}")
    return module.Reader() if root is None else module.Reader(root, detection_rates=rates)


def families(directory=None) -> dict[str, Family]:
    """Every panel family in ``directory/panels`` (``CONFIG_DIR``) by name, then the figures, which draw them."""
    directory = Path(directory or CONFIG_DIR)
    found = [Family(path) for path in sorted((directory / "panels").glob("*.yaml"))] + [Family(directory / FIGURES)]
    return {family.name: family for family in found}


def visual_index(directory=None) -> dict[str, Family]:
    """Every panel and figure, in render order, and the family it belongs to."""
    index = {}
    for family in families(directory).values():
        for name in family.visuals():
            if name in index:
                raise ValueError(f"{name} is a visual of both {index[name].name} and {family.name}")
            index[name] = family
    return index


@dataclass(frozen=True)
class Kind:
    """One kind of panel a reader draws: the frame ``build(data, ...)`` gives, drawn by ``draw(ax, frame, style, ...)``.

    ``ylabel`` may name ``{half}``, the attack half drawn, and a recipe's
    ``ylabel`` replaces it; ``fixed`` are drawer options the kind sets itself.
    """

    build: Callable
    draw: Callable
    ylabel: str
    fixed: dict = None


def plot_kind(kinds, data, *, kind="relation", style=None, ax=None, ylabel=None, **options):
    """Draw one panel of a reader's ``kinds``, into ``ax`` or a figure of its own.

    Each option goes to whichever of the kind's build and draw functions names
    it. One that only another kind takes is left out, since ``shared`` options
    reach every panel of a recipe; one no kind takes is an error.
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
    ylabel = (ylabel or spec.ylabel).format(half=str(options.get("half", "")).title())
    with style.rc():
        if ax is None:
            _, (ax,) = style.figure()
        entries = spec.draw(ax, frame, style, ylabel=ylabel, **draw, **(spec.fixed or {}))
    return PaperPlot(ax.figure, [ax], frame, entries, style)


def _keywords(function):
    """The options a build or draw function names; its ylabel is the kind's."""
    parameters = inspect.signature(function).parameters.values()
    return {p.name for p in parameters if p.kind is p.KEYWORD_ONLY} - {"ylabel"}


@dataclass
class PaperPlot:
    """A drawn figure: its figure and panels, the exact frame it drew, and its legend entries."""

    figure: object
    axes: list
    data: pd.DataFrame
    legend: dict  # legend text -> the artist it stands for
    style: PaperStyle

    def save(self, stem):
        """Write ``stem.png`` and ``stem.pdf`` at the style's resolution."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = []
        with self.style.rc():
            for extension in FORMATS:
                path = stem.with_suffix("." + extension)
                png = extension == "png"
                self.figure.savefig(path, dpi=self.style.dpi, transparent=not png,
                                    facecolor="white" if png else "none")  # fmt: skip
                paths.append(path)
        return paths

    def close(self):
        plt.close(self.figure)
