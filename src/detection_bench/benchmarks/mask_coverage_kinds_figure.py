"""Per-kind recall of the mask-coverage selection (`mask_coverage_kinds.recall_table`) as bars, one per system.

A module of its own because `mask_coverage_kinds` keys its count cache on its source, so redrawing re-scores nothing.
The kinds fall into three groups, each most frequent first: the fields of PII-RADAR's profile schema
(`scope.RADAR_KINDS`, which every variant edits), the other identifiers, and every other gold kind (dates,
organisations, quasi-identifiers, special categories, free text). The groups fill two columns at one row pitch, so
every bar has the same thickness, and a kind's row holds one bar per system, in the systems' order from the top.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory, offset_copy

from ..common.plot_utils import FIGURE_SIZE_TWOCOL_IN
from .mask_coverage_kinds import GOLD, LEVEL_TITLES, SPAN, kind_display_name
from .scope import RADAR_KINDS
from .surrogate_outcomes import BAR_EDGE

PROFILE_FIELDS = "Profile fields"
OTHER_IDENTIFIERS = "Other identifiers"
OTHER_KINDS = "Other kinds"
GROUPS = (PROFILE_FIELDS, OTHER_IDENTIFIERS, OTHER_KINDS)
# Identifier kinds outside the profile schema: the ids, account numbers, credentials and network, vehicle and biometric
# identifiers that `scope` reads into the rewriter prompts, with URLs and usernames.
OTHER_IDENTIFIER_KINDS = frozenset(
    {
        "GENERIC_ID",
        "ACCOUNT_NUMBER",
        "IBAN",
        "URL",
        "USERNAME",
        "PASSWORD",
        "PASS",
        "PIN",
        "API_KEY",
        "HTTP_COOKIE",
        "MAC",
        "LICENSE_PLATE",
        "VEHICLE_IDENTIFIER",
        "BIOMETRIC_IDENTIFIER",
    }
)
ROW_HEIGHT_IN = 0.16
HEIGHT_PADDING_IN = 0.7
TITLE_HEIGHT_IN = 0.25
# A group's heading starts this far right of the bars' baseline.
HEADING_INSET_PT = 2.0
# A group's heading takes one row, and GROUP_GAP_ROWS of space part it from the group above.
GROUP_GAP_ROWS = 0.6
# A kind's bars fill this share of its row together.
ROW_FILL = 0.8
RECALL_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)

# (row centre, text) pairs, from 0 at the top of a panel.
Rows = list[tuple[float, str]]


def kind_group(label: str) -> str:
    """The figure group of a gold label: a profile field, another identifier, or any other kind."""
    if label in RADAR_KINDS:
        return PROFILE_FIELDS
    return OTHER_IDENTIFIERS if label in OTHER_IDENTIFIER_KINDS else OTHER_KINDS


def row_label(label: str, gold: float, kind_names: Mapping[str, str] | None = None) -> str:
    """The kind's display name with its gold count, in thousands from 1,000 on: `Name (266k)`, `Religion (910)`."""
    count = f"{gold / 1000:.0f}k" if gold >= 1000 else f"{gold:.0f}"
    return f"{kind_display_name(label, kind_names)} ({count})"


def column_split(sizes: Sequence[int]) -> int:
    """How many of the groups (`sizes` rows each, in order) the first of two columns takes, so that the taller column
    is as short as possible; a single group takes the one column."""
    if len(sizes) < 2:
        return len(sizes)
    return min(range(1, len(sizes)), key=lambda split: max(sum(sizes[:split]), sum(sizes[split:])))


def _place(column: Sequence[tuple[str, Sequence[str]]]) -> tuple[Rows, Rows, float]:
    """The rows of a column's group headings and of its kinds, and how many rows the column takes."""
    headings: Rows = []
    kinds: Rows = []
    depth = 0.0
    for index, (group, labels) in enumerate(column):
        depth += GROUP_GAP_ROWS if index else 0.0
        headings.append((depth, group))
        kinds.extend((depth + 1 + offset, label) for offset, label in enumerate(labels))
        depth += 1 + len(labels)
    return headings, kinds, depth


def recall_figure(
    table: pd.DataFrame,
    systems: Sequence[str],
    *,
    names: Mapping[str, str],
    colors: Mapping[str, str],
    kind_names: Mapping[str, str] | None = None,
    level: str = SPAN,
    title: str | None = None,
) -> Figure:
    """`table` (`mask_coverage_kinds.recall_table` at `level`) as horizontal bars, one panel per column of groups.

    A row per kind, labelled with its gold count, holds a bar per system in its colour; a system without a value for
    the kind draws no bar there. The legend names the systems in the bars' order.
    """
    if table.empty:
        raise ValueError("No kinds to draw: the recall table is empty")
    labels_by_group = {group: [label for label in table.index if kind_group(label) == group] for group in GROUPS}
    groups = [(group, labels) for group, labels in labels_by_group.items() if labels]
    split = column_split([len(labels) + 1 for _, labels in groups])
    placed = [_place(column) for column in (groups[:split], groups[split:]) if column]
    depth = max(column_depth for *_, column_depth in placed)
    height = ROW_HEIGHT_IN * depth + HEIGHT_PADDING_IN + (TITLE_HEIGHT_IN if title else 0.0)
    figure, axes = plt.subplots(
        1, len(placed), figsize=(FIGURE_SIZE_TWOCOL_IN[0], height), squeeze=False, layout="constrained"
    )
    bar_height = ROW_FILL / len(systems)
    offset_by_system = {system: (index - (len(systems) - 1) / 2) * bar_height for index, system in enumerate(systems)}
    for axis, (headings, kinds, _) in zip(axes[0], placed):
        centres = np.array([centre for centre, _ in kinds])
        labels = [label for _, label in kinds]
        for system in systems:
            values = table.loc[labels, system].to_numpy(dtype=float)
            drawn = ~np.isnan(values)
            axis.barh(centres[drawn] + offset_by_system[system], values[drawn], height=bar_height,
                      color=colors[system], zorder=2, **BAR_EDGE)
        axis.set_yticks(centres, [row_label(label, table.at[label, GOLD], kind_names) for label in labels])
        heading_transform = offset_copy(
            blended_transform_factory(axis.transAxes, axis.transData), fig=figure, x=HEADING_INSET_PT, units="points"
        )
        for centre, group in headings:
            axis.text(0.0, centre, group, transform=heading_transform, ha="left", va="center", fontweight="bold",
                      fontsize="small")
        axis.set_ylim(depth - 0.5, -0.5)
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks(RECALL_TICKS, [f"{tick:g}" for tick in RECALL_TICKS])
        axis.set_xlabel(LEVEL_TITLES.get(level, level))
        axis.tick_params(axis="y", length=0)
        axis.xaxis.grid(True)
        axis.set_axisbelow(True)
    handles = [Patch(facecolor=colors[system], label=names[system], **BAR_EDGE) for system in systems]
    figure.legend(handles=handles, loc="outside upper center", ncol=len(systems), title=title,
                  title_fontsize=plt.rcParams["figure.titlesize"])
    return figure
