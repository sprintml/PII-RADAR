"""Figures whose panels are other families' single-panel visuals.

Each panel is drawn by its own family's plot function from its own recipe entry,
into one panel of a shared figure; the panels' legends are merged into one above
the row. Nothing is recomputed here, so a panel is exactly its stand-alone figure.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from .data import REPO, DataError
from .paper import (
    PaperPlot,
    PaperStyle,
    PaperTable,
    drawing_into,
    family_of,
    grid,
    rc,
    read_recipe,
)
from .style import paper_style

DEFAULT_CONFIG = REPO / "config/visualization/combined.yaml"


def load_config(path=DEFAULT_CONFIG) -> dict:
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected combined catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    return {**config, "output_root": root / config["output_root"], "config_path": path, "repository_root": root}


class CombinedData:
    """One warm data cache per family a panel comes from, created on first use."""

    family = "combined"

    def __init__(self, config=DEFAULT_CONFIG):
        self.config = load_config(config) if not isinstance(config, dict) else config
        self.root = self.config["repository_root"]
        self.parts = {}

    def part(self, family):
        if family.name not in self.parts:
            self.parts[family.name] = family.data(family.load_config())
        return self.parts[family.name]

    @property
    def used(self):
        return {path: digest for part in self.parts.values() for path, digest in part.used.items()}

    @property
    def reads(self):
        total = {}
        for part in self.parts.values():
            for kind, count in part.reads.items():
                total[kind] = total.get(kind, 0) + count
        return total

    @property
    def csv_reads(self):
        return self.reads.get("csv", 0)

    def watch_stamp(self):
        return tuple(stamp for part in self.parts.values() for stamp in part.watch_stamp())


def plot_row(data=None, *, style=None, panels):
    """``panels`` side by side, each from its own recipe entry, under one shared legend."""
    data = data or CombinedData()
    style = style or PaperStyle(width_pt=480, height_in=2.5, legend_columns=4)
    entries, tables = {}, []
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(panels), columns=len(panels))
        for ax, name in zip(axes.flat, panels):
            family = family_of(name)
            options, own, _ = read_recipe(family.recipe, name)
            own = replace(own, legend="inside", panel_titles=False, title=None)
            with drawing_into(ax):
                tables.append(family.plots[name](data.part(family), style=own, **options).table)
            if (legend := ax.get_legend()) is not None:
                # A legend keeps only copies of its handles, and an errorbar's
                # copy is its bare line; the labelled containers are the originals.
                drawn = {one.get_label(): one for one in ax.containers}
                for handle, text in zip(legend.legend_handles, legend.texts):
                    entries.setdefault(text.get_text(), drawn.get(text.get_text(), handle))
                legend.remove()
        # At the axis labels' size: the row's legend is read at the same distance they are.
        legend = fig.legend(list(entries.values()), list(entries), loc="outside upper center",
                   ncol=style.legend_columns or len(entries), frameon=False,
                   fontsize=style.label_size or style.font_size - 1,
                   handlelength=1.2, handletextpad=0.3, columnspacing=0.9)  # fmt: skip
        fig.canvas.draw()
        if legend.get_window_extent().width > fig.get_window_extent().width:
            raise ValueError("The shared legend is wider than the figure; widen it or give fewer legend_columns")
    table = PaperTable(
        "combined_row",
        pd.concat([one.data.assign(panel=one.name) for one in tables], ignore_index=True),
        " ".join(f"({chr(97 + k)}) {one.caption}" for k, one in enumerate(tables)),
        {"panels": list(panels)},
        {path: digest for one in tables for path, digest in one.sources.items()},
        str(data.root),
        data.family,
    )
    return PaperPlot(fig, axes, table, style)


PLOTS = {name: plot_row for name in ("combined_informia_extraction_joint", "combined_mia_extraction_masked_rewrite")}
