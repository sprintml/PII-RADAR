"""The paper's figures: one panel as it stands, or a row of panels under one legend.

Each panel is drawn by its own family's ``plot`` from its own recipe entry; in
a row, into one panel of a shared figure, so a panel is exactly its stand-alone
figure with the legend lifted out and merged with its neighbours' beside or
above the row.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .data import stamp
from .paper import PaperPlot, PaperStyle, visual_index
from .panels import figure_legend, legend, log_yaxis


class Reader:
    """The panels' families, whose own readers hold the data; it is shared with their stand-alone renders."""

    def __init__(self):
        self.families = {}

    def part(self, family):
        self.families[family.name] = family
        return family.data()

    def watch_stamp(self):
        """The panels' recipes and inputs: a row is redrawn when either changes."""
        return tuple(
            item
            for family in self.families.values()
            for item in ((str(family.recipe), stamp(family.recipe)), *family.data().watch_stamp())
        )


def plot(data, *, style=None, panel=None, panels=None, titles=None, sharey=False):
    """``panel`` drawn as it stands, or ``panels`` side by side, each from its own recipe entry, under one legend.

    ``titles`` names each panel above it, for panels that read one quantity on
    different runs. ``sharey`` puts every panel on the union of their y limits,
    for panels that read one quantity; by default each keeps its own. The legend
    sits above the row, or in a column beside it with ``style.legend: right``.
    A single ``panel`` keeps its own style and legend, at the figure's resolution.
    """
    if (panel is None) == (panels is None):
        raise ValueError("A figure is one panel or a row of panels")
    index = visual_index()
    if unknown := [name for name in panels or [panel] if name not in index]:
        raise ValueError(f"Unknown panels {unknown}; see --list-visuals")
    if panel is not None:
        family = index[panel]
        options, own = family.options(panel)
        own = replace(own, dpi=style.dpi) if style else own
        return family.module().plot(data.part(family), style=own, **options)
    style = style or PaperStyle(width_pt=760, height_in=2.5, label_size=12)
    if titles is not None and len(titles) != len(panels):
        raise ValueError("titles must name every panel")
    entries, frames = {}, []
    with style.rc():
        fig, axes = style.figure(len(panels))
        for ax, name, title in zip(axes, panels, titles or [None] * len(panels)):
            family = index[name]
            options, own = family.options(name)
            part = family.module().plot(data.part(family), style=replace(own, legend=False), ax=ax, **options)
            if title:
                # At the panel's own axis-label size, which its recipe sets: a title is read with them.
                ax.set_title(title, fontsize=ax.xaxis.label.get_fontsize())
            for text, handle in part.legend.items():
                entries.setdefault(text, handle)
            frames.append(part.data.assign(panel=name))
        if sharey:
            lows, highs = zip(*(ax.get_ylim() for ax in axes))
            for ax in axes:
                # A log panel labels the levels of its own span, so it is relabelled over the shared one.
                if ax.get_yscale() == "log":
                    log_yaxis(ax, min(lows), max(highs))
                else:
                    ax.set_ylim(min(lows), max(highs))
        if style.legend == "right":
            legend(axes[-1], entries, style)
        else:
            # At the axis labels' size: the row's legend is read at the distance they are.
            figure_legend(fig, entries, columns=style.legend_columns, fontsize=style.label_size or style.font_size - 1,
                          handlelength=1.2, handletextpad=0.3, columnspacing=0.9)  # fmt: skip
    return PaperPlot(fig, axes, pd.concat(frames, ignore_index=True), entries, style)
