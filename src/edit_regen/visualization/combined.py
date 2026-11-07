"""Figures whose panels are other families' visuals, drawn side by side under one legend.

Each panel is drawn by its own family's ``plot`` from its own recipe entry into
one panel of a shared figure, so a panel is exactly its stand-alone figure with
the legend lifted out and merged with its neighbours' above the row.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .paper import PaperPlot, PaperStyle, family_of, figure, rc, read_recipe
from .relation import _legend, figure_legend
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


def plot(data, *, style=None, panels, titles=None, sharey=False):
    """``panels`` side by side, each from its own recipe entry, under one shared legend.

    ``titles`` names each panel above it, for panels that read one quantity on
    different runs. ``sharey`` puts every panel on the union of their y limits,
    for panels that read one quantity; by default each keeps its own. The legend
    sits above the row, or in a column beside it with ``style.legend: right``.
    """
    style = style or PaperStyle(width_pt=760, height_in=2.5, label_size=12)
    if titles is not None and len(titles) != len(panels):
        raise ValueError("titles must name every panel")
    entries, frames, table = {}, [], []
    with paper_style(style.dpi), rc(style):
        fig, axes = figure(style, len(panels))
        for ax, name, title in zip(axes, panels, titles or [None] * len(panels)):
            family = family_of(name)
            options, own, _ = read_recipe(family.recipe, name)
            part = family.load().plot(data.part(family), style=replace(own, legend=False), ax=ax, **options)
            if title:
                # At the panel's own axis-label size, which its recipe sets: a title is read with them.
                ax.set_title(title, fontsize=ax.xaxis.label.get_fontsize())
            for text, handle in part.legend.items():
                entries.setdefault(text, handle)
            frames.append(part.data.assign(panel=name))
            table.extend(part.table)
        if sharey:
            lows, highs = zip(*(ax.get_ylim() for ax in axes))
            for ax in axes:
                ax.set_ylim(min(lows), max(highs))
        if style.legend == "right":
            _legend(axes[-1], entries, style, None)
        else:
            # At the axis labels' size: the row's legend is read at the distance they are.
            figure_legend(
                fig, list(entries.values()), list(entries), columns=style.legend_columns,
                fontsize=style.label_size or style.font_size - 1, handlelength=1.2, handletextpad=0.3,
                columnspacing=0.9,
            )  # fmt: skip
    # A table only when every panel has one: a row of bar panels is also a table of their values.
    table = table if len(table) == len(panels) else []
    return PaperPlot(fig, axes, pd.concat(frames, ignore_index=True), entries, style, table)
