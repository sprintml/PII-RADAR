"""Figures whose panels are other families' visuals, drawn side by side under one legend.

Each panel is drawn by its own family's ``plot`` from its own recipe entry into
one panel of a shared figure, so a panel is exactly its stand-alone figure with
the legend lifted out and merged with its neighbours' above the row.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .paper import PaperPlot, PaperStyle, family_of, figure, rc, read_recipe
from .relation import figure_legend
from .style import paper_style


class CombinedData:
    """One warm data cache per family a panel comes from, created on first use."""

    def __init__(self, catalog=None, *, data_root=None):
        self.parts = {}

    def part(self, family):
        if family.name not in self.parts:
            self.parts[family.name] = family.data()
        return self.parts[family.name]

    def watch_stamp(self):
        return tuple(stamp for part in self.parts.values() for stamp in part.watch_stamp())


def plot(data, *, style=None, panels, sharey=False):
    """``panels`` side by side, each from its own recipe entry, under one shared legend.

    ``sharey`` puts every panel on the union of their y limits, for panels that
    read one quantity; by default each keeps its own.
    """
    style = style or PaperStyle(width_pt=760, height_in=2.5, label_size=12)
    entries, frames, table = {}, [], []
    with paper_style(style.dpi), rc(style):
        fig, axes = figure(style, len(panels))
        for ax, name in zip(axes, panels):
            family = family_of(name)
            options, own, _ = read_recipe(family.recipe, name)
            part = family.load().plot(data.part(family), style=replace(own, legend=False), ax=ax, **options)
            for text, handle in part.legend.items():
                entries.setdefault(text, handle)
            frames.append(part.data.assign(panel=name))
            table.extend(part.table)
        if sharey:
            lows, highs = zip(*(ax.get_ylim() for ax in axes))
            for ax in axes:
                ax.set_ylim(min(lows), max(highs))
        # At the axis labels' size: the row's legend is read at the distance they are.
        figure_legend(
            fig, list(entries.values()), list(entries), columns=style.legend_columns,
            fontsize=style.label_size or style.font_size - 1, handlelength=1.2, handletextpad=0.3, columnspacing=0.9,
        )  # fmt: skip
    # A table only when every panel has one: a row of bar panels is also a table of their values.
    table = table if len(table) == len(panels) else []
    return PaperPlot(fig, axes, pd.concat(frames, ignore_index=True), entries, style, table)
