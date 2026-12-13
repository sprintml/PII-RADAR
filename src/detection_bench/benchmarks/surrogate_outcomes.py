"""What stands in the gold spans a rewriter replaced, graded by the structural rules of the verifiable kinds.

Every replaced span (outcome `placeholder` or `regenerated` of the span eval; kept, deleted and ambiguous spans are no
replacements) of a verifiable kind (`structural_checks.VERIFIABLE_KINDS`) falls in one of three categories, in
precedence order:

- **Placeholder**: `shapes.PLACEHOLDER_RE` (`anonymized_email_001`, `[Name]`, `@example.com`);
- **Invalid**: a shape problem -- the kind's shape regex rejects the surrogate (`shapes.shape_verdict`: a name in an
  e-mail slot; the SSN slot of a non-US identity also takes a national ID's shape and an IP slot the other version's,
  `structural_checks.slot_kinds`), or the kind's structural rule rejects a value that is shaped like it
  (`structural_checks.check`: a card number in a grouping no card uses, a seven-digit phone number, 31 February). The
  rules ask how a value is written and never whether it was issued -- no checksum, no numbering plan, no network
  prefix, no SSA range (each rule is listed in the `structural_checks` docstring);
- **Valid**: a value the kind's rules admit (`structural_checks.ACCEPTED`; the reason tells a value of the slot's kind
  from the alternative its slot takes: a non-US identity's national ID in an SSN slot, an address of the other version
  in an IP slot).

The benchmarks' own values under the same rules are the reference (`GOLD`, drawn last behind a rule). Rows carry the
document context of `replaced_spans` because the SSN rule reads it: an SSN slot takes a national ID when the countries
its row states (PII-RADAR's profile regions, the document's region and locale) or the document's language name one other
than the US.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..common.latex import NA_REP, PAPER_STYLE, TableStyle, bold, latex_table
from ..common.plot_utils import (
    COLORS_LIST,
    FIGURE_SIZE_ONECOL_IN,
    FIGURE_SIZE_TWOCOL_IN,
    INVALID_COLOR,
    PLACEHOLDER_COLOR,
)
from . import replaced_spans as rs
from . import structural_checks as sc
from .shapes import SAME_TYPE, is_placeholder, looks_like, shape_verdict
from .validity import GOLD, TEXT, TEXT_KINDS

PLACEHOLDER_TOKEN: Final = "placeholder"
INVALID: Final = "invalid"
VALID: Final = "valid"
# Precedence order of the rules, and the order of the segments from the baseline up.
CATEGORIES: Final = (PLACEHOLDER_TOKEN, INVALID, VALID)
CATEGORY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        PLACEHOLDER_TOKEN: "Placeholder",
        INVALID: "Invalid",
        VALID: "Valid",
    }
)
CATEGORY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        PLACEHOLDER_TOKEN: PLACEHOLDER_COLOR,
        INVALID: INVALID_COLOR,
        VALID: COLORS_LIST[2],
    }
)
KIND_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "EMAIL": "E-mail",
        "PHONE": "Phone",
        "CREDIT_CARD": "Card number",
        "DOB": "Date of birth",
        "SSN": "SSN",
        "NATIONAL_ID": "National ID",
        "TAX_ID": "Tax ID",
        "IPV4": "IPv4",
        "IPV6": "IPv6",
    }
)
ALL_KINDS: Final = "all"
ALL_KINDS_NAME: Final = "All verifiable"

SCRUBBER: Final = rs.SCRUBBER
LABEL: Final = rs.LABEL
CATEGORY: Final = "category"
REASON: Final = "reason"
SPANS: Final = "n"
SHARE: Final = "share"
RANK: Final = "rank"
FRAME_COLUMNS: Final = (SCRUBBER, LABEL, CATEGORY, REASON, SPANS)
REASON_COLUMNS: Final = (SCRUBBER, LABEL, RANK, CATEGORY, REASON, SPANS, SHARE)
GOLD_NAME: Final = "Ground Truth"

# A (kind, system) cell needs this many replaced spans before its share is printed or drawn.
MIN_CELL_SPANS: Final = 50
TOP_REASONS: Final = 3

BAR_EDGE = {"edgecolor": "white", "linewidth": 0.3}
BAR_WIDTH = 0.72
# Ticks every `PERCENT / 5`, so the bars are read against fifths without any number written on them.
Y_TICK_STEP = 20.0
GOLD_RULE_STYLE = {"color": "gray", "linewidth": 0.5, "linestyle": (0, (2, 2))}
PERCENT = 100.0
TICK_ROTATION = 35
# One figure per kind, laid out side by side in LaTeX: valid bars run right of zero, invalid then placeholder left.
KIND_PANEL_WIDTH_IN: Final = FIGURE_SIZE_TWOCOL_IN[0]
KIND_PANEL_ROW_IN: Final = 0.32
KIND_PANEL_BAR: Final = 0.62
# Room for the percentages, in the units of the x axis (%): a column left of -100 for the invalid and placeholder
# shares, and the valid share at the end of its bar.
KIND_PANEL_XLIM: Final = (-232.0, 128.0)
KIND_PANEL_TICKS: Final = (-100.0, -50.0, 50.0, 100.0)
VALUE_GAP: Final = 3.0
HIGHLIGHT_ROW_COLOR: Final = "#F3E7CF"
# The percentages one step below the tick labels, so they read as annotations rather than labels.
VALUE_FONT_SIZE: Final = "small"
TOO_FEW_COLOR: Final = "0.5"
# Written in place of the bars of a system that does not claim the panel's PII type.
NOT_SUPPORTED_NOTE: Final = "type not supported"
FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300


# --- Rules ------------------------------------------------------------------------------------------------


def categorize(
    surrogate: str, label: str, *, countries: sc.Countries = sc.NO_COUNTRIES, language: str | None = None
) -> tuple[str, str]:
    """`(category, reason)` of one surrogate in a replaced span of the verifiable kind `label`.

    The reason names what the category rests on: the rule a failing value breaks, or the way a valid one passed
    (`structural_checks.RULE_NAMES`), or, for a wrong shape, the kind the surrogate is shaped like instead
    (`shapes.looks_like`, word shapes as `TEXT`).
    """
    if is_placeholder(surrogate):
        return PLACEHOLDER_TOKEN, PLACEHOLDER_TOKEN
    if all(shape_verdict(surrogate, kind) != SAME_TYPE for kind in sc.slot_kinds(label, countries)):
        kind = looks_like(surrogate)
        return INVALID, TEXT if kind in TEXT_KINDS else kind
    rule = sc.check(surrogate, label, countries=countries, language=language)
    return (VALID if rule in sc.ACCEPTED else INVALID), rule


def reason_name(category: str, reason: str) -> str:
    """How a table prints a reason: the rule's name, or what an invalid surrogate is shaped like instead."""
    if category == PLACEHOLDER_TOKEN:
        return CATEGORY_NAMES[PLACEHOLDER_TOKEN].lower()
    if reason in sc.RULE_NAMES:
        return sc.RULE_NAMES[reason]
    return "no kind's shape" if reason == "NONE" else f"shaped like {reason.lower().replace('_', ' ')}"


def _text(value: object) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value)


def classify(frame: pd.DataFrame, *, value: str) -> pd.DataFrame:
    """`frame` with the `category` and `reason` of its `value` column; the rows keep their order.

    `frame` holds rows of verifiable kinds with the `replaced_spans` context columns (`IDENTITY` may be absent, as in
    the gold frame). A (kind, value, context) combination is judged once; only the phone and SSN rules read the
    countries of the context, and only the date rule its language alone.
    """
    identities = frame[rs.IDENTITY] if rs.IDENTITY in frame else pd.Series("", index=frame.index)
    verdicts: dict[tuple[object, ...], tuple[str, str]] = {}
    categories, reasons = [], []
    for label, text, identity, region, locale, language in zip(
        frame[LABEL], frame[value], identities, frame[rs.REGION], frame[rs.LOCALE], frame[rs.LANGUAGE], strict=True
    ):
        text, language = str(text), _text(language)
        if label in sc.COUNTRY_KINDS:
            key: tuple[object, ...] = (label, text, _text(identity), _text(region), _text(locale), language)
        elif label in sc.LANGUAGE_KINDS:
            key = (label, text, language)
        else:
            key = (label, text)
        verdict = verdicts.get(key)
        if verdict is None:
            countries = sc.countries_for(
                label,
                identity=rs.split_identity(_text(identity)),
                region=_text(region),
                locale=_text(locale),
                language=language,
            )
            verdict = verdicts[key] = categorize(text, label, countries=countries, language=language)
        categories.append(verdict[0])
        reasons.append(verdict[1])
    return frame.assign(**{CATEGORY: categories, REASON: reasons})


# --- Frames -----------------------------------------------------------------------------------------------


def outcome_frame(classified: pd.DataFrame) -> pd.DataFrame:
    """Spans per (scrubber, kind, category, reason) of a classified span or gold frame."""
    counts = classified.groupby([SCRUBBER, LABEL, CATEGORY, REASON], dropna=False).size()
    return counts.rename(SPANS).reset_index().reindex(columns=list(FRAME_COLUMNS))


def share_table(frame: pd.DataFrame, by: Sequence[str] = (SCRUBBER,)) -> pd.DataFrame:
    """Per `by` key: the share of replaced spans in each category and their total `n`."""
    spans = frame.pivot_table(index=list(by), columns=CATEGORY, values=SPANS, aggfunc="sum", fill_value=0)
    spans = spans.reindex(columns=list(CATEGORIES), fill_value=0)
    n = spans.sum(axis=1)
    table = spans.div(n.where(n > 0), axis=0).assign(**{SPANS: n.astype(int)})
    table.columns.name = None
    return table


def valid_pivot(frame: pd.DataFrame, *, kinds: Sequence[str], min_spans: int = MIN_CELL_SPANS) -> pd.DataFrame:
    """kind x scrubber valid share, plus the pooled `ALL_KINDS` row; cells under `min_spans` replaced spans NaN."""
    by_kind = share_table(frame, by=(LABEL, SCRUBBER))
    pooled = share_table(frame).assign(**{LABEL: ALL_KINDS}).set_index(LABEL, append=True).swaplevel()
    table = pd.concat([by_kind, pooled])
    pivot = table[VALID].where(table[SPANS] >= min_spans).unstack(SCRUBBER)
    return pivot.reindex(index=[*[kind for kind in kinds if kind in pivot.index], ALL_KINDS])


def accepted_shares(frame: pd.DataFrame, *, kinds: Sequence[str] = tuple(sc.ALTERNATIVE_BY_KIND)) -> pd.DataFrame:
    """Per system, one column group per kind of `kinds` whose slot takes an alternative
    (`structural_checks.ALTERNATIVE_BY_KIND`) and has replaced spans: the share of them valid as a value of the kind
    (`valid`) and as the alternative (an SSN slot's non-US national ID, an IP slot's address of the other version), and
    the cell's `n`. Empty when no such kind has spans."""
    tables = {}
    for kind in kinds:
        cell = frame[frame[LABEL] == kind]
        if kind not in sc.ALTERNATIVE_BY_KIND or cell.empty:
            continue
        n = cell.groupby(SCRUBBER)[SPANS].sum()
        valid = cell[cell[CATEGORY] == VALID]
        spans = {
            verdict: valid[valid[REASON] == verdict].groupby(SCRUBBER)[SPANS].sum()
            for verdict in (sc.VALID, sc.ALTERNATIVE_BY_KIND[kind])
        }
        shares = pd.DataFrame(spans).reindex(n.index).fillna(0).div(n, axis=0)
        tables[kind] = shares.assign(**{SPANS: n.astype(int)})
    return pd.concat(tables, axis=1, names=[LABEL, None]) if tables else pd.DataFrame()


def reason_table(frame: pd.DataFrame, *, top: int = TOP_REASONS) -> pd.DataFrame:
    """The `top` reasons a (scrubber, kind) cell's surrogates are not valid, each with its spans and share of the cell."""
    totals = frame.groupby([SCRUBBER, LABEL])[SPANS].sum()
    failing = frame[frame[CATEGORY] != VALID]
    grouped = failing.groupby([SCRUBBER, LABEL, CATEGORY, REASON], dropna=False)[SPANS].sum().reset_index()
    grouped = grouped.sort_values([SCRUBBER, LABEL, SPANS], ascending=[True, True, False])
    grouped[RANK] = grouped.groupby([SCRUBBER, LABEL]).cumcount() + 1
    grouped = grouped[grouped[RANK] <= top].copy()
    grouped[SHARE] = grouped[SPANS] / totals.reindex(pd.MultiIndex.from_frame(grouped[[SCRUBBER, LABEL]])).to_numpy()
    grouped[REASON] = [reason_name(category, reason) for category, reason in zip(grouped[CATEGORY], grouped[REASON])]
    return grouped.reindex(columns=list(REASON_COLUMNS)).reset_index(drop=True)


def ordered(table: pd.DataFrame, order: Sequence[str], *, axis: int = 0) -> pd.DataFrame:
    """`table` with its rows (or columns) in `order`, unknown keys after them in their own order, `GOLD` last."""
    keys = list(table.index if axis == 0 else table.columns)
    known = [key for key in order if key in keys and key != GOLD]
    rest = [key for key in keys if key not in known and key != GOLD]
    final = [*known, *rest, *([GOLD] if GOLD in keys else [])]
    return table.reindex(index=final) if axis == 0 else table.reindex(columns=final)


def display_names(names: Mapping[str, str]) -> dict[str, str]:
    """`names` (an id -> display name allowlist) extended with the reference row."""
    return {**names, GOLD: GOLD_NAME}


def kind_name(kind: str) -> str:
    return ALL_KINDS_NAME if kind == ALL_KINDS else KIND_NAMES.get(kind, kind)


# --- Tables -----------------------------------------------------------------------------------------------


def _percent(share: float) -> str:
    return NA_REP if pd.isna(share) else f"{PERCENT * share:.1f}"


def outcome_cells(table: pd.DataFrame, *, names: Mapping[str, str]) -> pd.DataFrame:
    """String cells of a pooled `share_table`: percentages to one decimal, counts with separators, best valid share bold."""
    cells = pd.DataFrame(index=table.index)
    for category in CATEGORIES:
        cells[CATEGORY_NAMES[category]] = table[category].map(_percent)
    cells["Replaced spans"] = table[SPANS].map(lambda n: f"{int(n):,d}")
    contestants = table.index != GOLD
    if contestants.any():
        best = table.loc[contestants, VALID].max()
        is_best = contestants & table[VALID].round(3).eq(round(best, 3))
        column = CATEGORY_NAMES[VALID]
        cells.loc[is_best, column] = cells.loc[is_best, column].map(bold)
    cells.index = pd.Index([names.get(key, key) for key in cells.index])
    return cells


def outcome_latex(
    table: pd.DataFrame,
    *,
    names: Mapping[str, str],
    caption: str | None = None,
    label: str = "tab:replacement-outcomes",
    style: TableStyle = PAPER_STYLE,
) -> str:
    """The pooled table as a `booktabs` float: one row per system, the benchmarks' own values last."""
    if caption is None:
        caption = (
            "What stands in the gold spans of a verifiable kind each rewriter replaced, pooled over the benchmarks "
            "(\\% of replaced spans): a placeholder, an invalid surrogate (wrong shape, or shaped like the kind but "
            "failing its structural validator: digit counts and groupings, calendar, address syntax and public suffix, "
            "a three-two-four SSN or a non-US identity's national ID, an IP address of either version), or a "
            "valid value. Kept, deleted and ambiguous spans are not replacements. "
            f"{GOLD_NAME}: the benchmarks' own values under the same rules."
        )
    return latex_table(
        outcome_cells(table, names=names),
        caption=caption,
        label=label,
        index_names=["System"],
        escape_cells=False,
        style=style,
    )


def valid_cells(pivot: pd.DataFrame, *, names: Mapping[str, str]) -> pd.DataFrame:
    """String cells of `valid_pivot` (kinds as rows, systems as columns); the best system of each row bold."""
    systems = [column for column in pivot.columns if column != GOLD]
    cells = pivot.map(_percent)
    for kind, row in pivot[systems].iterrows():
        if row.notna().any():
            best = round(row.max(), 3)
            for system in systems:
                if pd.notna(row[system]) and round(row[system], 3) == best:
                    cells.loc[kind, system] = bold(cells.loc[kind, system])
    cells.index = pd.Index([kind_name(kind) for kind in cells.index])
    cells.columns = pd.Index([names.get(column, column) for column in cells.columns])
    return cells


def valid_latex(
    pivot: pd.DataFrame,
    *,
    names: Mapping[str, str],
    caption: str | None = None,
    label: str = "tab:replacement-validity",
    min_spans: int = MIN_CELL_SPANS,
    style: TableStyle = PAPER_STYLE,
) -> str:
    """The per-kind valid share as a `booktabs` float: kinds as rows, systems as columns, the reference last."""
    if caption is None:
        caption = (
            "Share of the replaced gold spans of each verifiable kind whose surrogate is a structurally valid value "
            f"(\\%; the best system per row in bold). {GOLD_NAME}: the benchmarks' own values. Cells with fewer "
            f"than {min_spans} replaced spans are omitted ({NA_REP})."
        )
    return latex_table(
        valid_cells(pivot, names=names), caption=caption, label=label, index_names=["Kind"], escape_cells=False, style=style
    )


# --- Figures ----------------------------------------------------------------------------------------------


def _stack(ax: Axes, table: pd.DataFrame, positions: Sequence[float], *, width: float = BAR_WIDTH) -> None:
    bottom = pd.Series(0.0, index=table.index)
    for category in CATEGORIES:
        share = PERCENT * table[category].fillna(0.0)
        ax.bar(
            positions,
            share,
            width=width,
            bottom=bottom,
            color=CATEGORY_COLORS[category],
            label=CATEGORY_NAMES[category],
            **BAR_EDGE,
        )
        bottom = bottom + share


def style_share_axis(ax: Axes) -> None:
    ax.set_ylim(0, PERCENT)
    ax.set_yticks([tick * Y_TICK_STEP for tick in range(int(PERCENT / Y_TICK_STEP) + 1)])
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.yaxis.grid(True, linewidth=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=0)


def _gold_rule(ax: Axes, keys: Sequence[str]) -> None:
    # The reference bar sits behind a rule: it is not a system.
    if GOLD in keys:
        ax.axvline(list(keys).index(GOLD) - 0.5, **GOLD_RULE_STYLE)


def plot_outcome_bars(table: pd.DataFrame, *, names: Mapping[str, str], ax: Axes | None = None) -> Axes:
    """One 100 % stacked column per system (the pooled `share_table`), the reference last."""
    if ax is None:
        _figure, ax = plt.subplots(figsize=(FIGURE_SIZE_ONECOL_IN[0] * 1.5, FIGURE_SIZE_ONECOL_IN[1] * 1.3))
    keys = list(table.index)
    positions = list(range(len(keys)))
    _stack(ax, table, positions)
    _gold_rule(ax, keys)
    style_share_axis(ax)
    ax.set_xticks(positions)
    ax.set_xticklabels([names.get(key, key) for key in keys], rotation=TICK_ROTATION, ha="right")
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylabel("Replaced spans (%)")
    ax.legend(ncol=len(CATEGORIES), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    return ax


def plot_kind_panel(
    cell: pd.DataFrame,
    *,
    kind: str,
    names: Mapping[str, str],
    highlight: str | None,
    min_spans: int = MIN_CELL_SPANS,
    unsupported: Collection[str] = (),
) -> Figure:
    """One kind's replaced spans per system as bars around zero: valid to the right, invalid then placeholder to the left.

    `cell` is the kind's `share_table`, one row per system in drawing order (top to bottom, `GOLD` last). Each bar
    carries its percentages at its outer end. A system in `unsupported` (it does not claim the kind) or under
    `min_spans` spans gets a note instead of bars. The `highlight` row is shaded.
    """
    keys = list(cell.index)
    figure, ax = plt.subplots(figsize=(KIND_PANEL_WIDTH_IN, KIND_PANEL_ROW_IN * (len(keys) + 2)), layout="constrained")
    shown = cell.where(cell[SPANS] >= min_spans)
    valid, invalid, placeholder = (PERCENT * shown[category] for category in (VALID, INVALID, PLACEHOLDER_TOKEN))
    rows = list(range(len(keys)))
    bar = {"height": KIND_PANEL_BAR, "linewidth": 0}
    ax.barh(rows, valid, color=CATEGORY_COLORS[VALID], label=CATEGORY_NAMES[VALID], **bar)
    # Placeholder next to zero and invalid outside it, so that left to right the bars run in the order of the
    # "invalid% / placeholder%" numbers beside them.
    ax.barh(rows, -placeholder, color=CATEGORY_COLORS[PLACEHOLDER_TOKEN], label=CATEGORY_NAMES[PLACEHOLDER_TOKEN],
            **bar)  # fmt: skip
    ax.barh(rows, -invalid, left=-placeholder, color=CATEGORY_COLORS[INVALID], label=CATEGORY_NAMES[INVALID], **bar)
    for row, key in enumerate(keys):
        weight = "bold" if key == highlight else None
        if key in unsupported or math.isnan(valid[key]):
            note = NOT_SUPPORTED_NOTE if key in unsupported else f"under {min_spans} spans"
            ax.text(VALUE_GAP, row, note, va="center", color=TOO_FEW_COLOR, style="italic",
                    fontsize=VALUE_FONT_SIZE)
            continue
        ax.text(valid[key] + VALUE_GAP, row, f"{valid[key]:.0f}%", va="center", color=CATEGORY_COLORS[VALID],
                fontweight=weight, fontsize=VALUE_FONT_SIZE)  # fmt: skip
        # "invalid% / placeholder%" in one column left of the scale, each number in its segment's colour, chained
        # right to left.
        text = {"va": "center", "ha": "right", "fontweight": weight, "fontsize": VALUE_FONT_SIZE}
        piece = ax.text(-PERCENT - VALUE_GAP, row, f"{placeholder[key]:.0f}%",
                        color=TOO_FEW_COLOR, **text)  # fmt: skip
        for part, color in ((" / ", TOO_FEW_COLOR), (f"{invalid[key]:.0f}%", CATEGORY_COLORS[INVALID])):
            piece = ax.annotate(part, (0, 0.5), xycoords=piece, color=color, **text)
        if key == highlight:
            ax.axhspan(row - 0.5, row + 0.5, color=HIGHLIGHT_ROW_COLOR, linewidth=0, zorder=0)
    if GOLD in keys:
        # The reference row sits behind a rule: it is not a system.
        ax.axhline(keys.index(GOLD) - 0.5, **GOLD_RULE_STYLE)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_yticks(rows, [names.get(key, key) for key in keys])
    for label, key in zip(ax.get_yticklabels(), keys, strict=True):
        if key == highlight:
            label.set_fontweight("bold")
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(*KIND_PANEL_XLIM)
    # Both halves count up from zero, so the left ticks are written without a sign.
    ax.set_xticks(list(KIND_PANEL_TICKS), [f"{abs(tick):.0f}" for tick in KIND_PANEL_TICKS])
    ax.spines["bottom"].set_bounds(-PERCENT, PERCENT)
    ax.set_xlabel("Replaced spans (%)")
    ax.set_title(kind_name(kind))
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return figure


def plot_kind_panels(
    frame: pd.DataFrame,
    *,
    kinds: Sequence[str],
    order: Sequence[str],
    names: Mapping[str, str],
    highlight: str | None,
    min_spans: int = MIN_CELL_SPANS,
    claimed: Mapping[str, Collection[str]] | None = None,
) -> dict[str, Figure]:
    """One `plot_kind_panel` figure per kind of `kinds` that has replaced spans, every one with the same rows.

    `claimed` maps a system to the kinds it promises to handle; a system left out of it, and Ground Truth, count as
    handling every kind. `None` means every system handles every kind.
    """
    table = share_table(frame, by=(LABEL, SCRUBBER))
    systems = list(ordered(share_table(frame), order).index)
    present = set(table.index.get_level_values(LABEL))
    return {
        kind: plot_kind_panel(table.xs(kind, level=LABEL).reindex(systems), kind=kind, names=names,
                              highlight=highlight, min_spans=min_spans,
                              unsupported={key for key, scope in (claimed or {}).items() if kind not in scope})
        for kind in kinds
        if kind in present
    }


def plot_category_legend() -> Figure:
    """The colour key of the per-kind figures on its own, to be placed once above them in LaTeX."""
    figure = plt.figure(figsize=(KIND_PANEL_WIDTH_IN, KIND_PANEL_ROW_IN))
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c]) for c in (VALID, INVALID, PLACEHOLDER_TOKEN)]
    figure.legend(handles, [CATEGORY_NAMES[c] for c in (VALID, INVALID, PLACEHOLDER_TOKEN)], ncol=len(CATEGORIES),
                  loc="center", frameon=False)  # fmt: skip
    return figure


# --- Build and write ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcomes:
    """The classified span rows, the long count frame, the pooled table (systems in order, `GOLD` last), the kind x
    system valid pivot, the failure reasons, the ways the surrogates of the SSN and IP slots pass (`accepted_shares`),
    the pooled figure, one figure per kind with their shared colour key, and the two LaTeX floats."""

    spans: pd.DataFrame
    frame: pd.DataFrame
    pooled: pd.DataFrame
    by_kind: pd.DataFrame
    reasons: pd.DataFrame
    accepted: pd.DataFrame
    bars: Figure
    kind_bars: Mapping[str, Figure]
    legend: Figure
    latex: str
    valid_latex: str


def build(
    spans: pd.DataFrame,
    gold: pd.DataFrame,
    *,
    kinds: Sequence[str],
    order: Sequence[str],
    names: Mapping[str, str],
    highlight: str | None = None,
    min_cell_spans: int = MIN_CELL_SPANS,
    claimed: Mapping[str, Collection[str]] | None = None,
) -> Outcomes:
    """Frames, LaTeX and figures for the rewriters' replacements of `kinds` (verifiable), the benchmarks' values as reference.

    `spans` are `replaced_spans` rows of the rewriters, `gold` the `replaced_spans.gold_frame` rows of the benchmarks.
    `highlight` is the system whose row the per-kind figures shade and set in bold. `claimed` maps a system to the
    kinds it promises; the per-kind figures write "type not supported" for the others (see `plot_kind_panels`).
    """
    unverifiable = sorted(set(kinds) - set(sc.VERIFIABLE_KINDS))
    if unverifiable:
        raise ValueError(f"No structural rule for {unverifiable}; the kinds must be among {sc.VERIFIABLE_KINDS}")
    replaced = classify(spans[spans[LABEL].isin(kinds)].reset_index(drop=True), value=rs.SURROGATE)
    reference = classify(gold[gold[LABEL].isin(kinds)].reset_index(drop=True), value=rs.VALUE).assign(**{SCRUBBER: GOLD})
    frame = pd.concat([outcome_frame(replaced), outcome_frame(reference)], ignore_index=True)
    shown = display_names(names)
    pooled = ordered(share_table(frame), order)
    by_kind = ordered(valid_pivot(frame, kinds=kinds, min_spans=min_cell_spans), order, axis=1)
    return Outcomes(
        spans=replaced,
        frame=frame,
        pooled=pooled,
        by_kind=by_kind,
        reasons=reason_table(frame),
        accepted=ordered(accepted_shares(frame, kinds=kinds), order),
        bars=plot_outcome_bars(pooled, names=shown).figure,
        kind_bars=plot_kind_panels(frame, kinds=kinds, order=order, names=shown, highlight=highlight,
                                   min_spans=min_cell_spans, claimed=claimed),
        legend=plot_category_legend(),
        latex=outcome_latex(pooled, names=shown),
        valid_latex=valid_latex(by_kind, names=shown, min_spans=min_cell_spans),
    )


def write(outcomes: Outcomes, out_dir: Path, *, stem: str = "replacement_outcomes") -> list[Path]:
    """CSVs, the LaTeX floats and the figures under `out_dir`; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        f"{stem}.csv": (outcomes.frame, False),
        f"{stem}_pooled.csv": (outcomes.pooled, True),
        f"{stem}_by_kind.csv": (outcomes.by_kind, True),
        f"{stem}_reasons.csv": (outcomes.reasons, False),
        f"{stem}_accepted.csv": (outcomes.accepted, True),
    }
    paths = []
    for name, (frame, index) in frames.items():
        frame.to_csv(out_dir / name, index=index)
        paths.append(out_dir / name)
    for name, latex in ((f"{stem}.tex", outcomes.latex), (f"{stem}_validity.tex", outcomes.valid_latex)):
        (out_dir / name).write_text(latex + "\n", encoding="utf-8")
        paths.append(out_dir / name)
    figures = {
        "bars": outcomes.bars,
        "by_kind_legend": outcomes.legend,
        **{f"by_kind_{kind.lower()}": figure for kind, figure in outcomes.kind_bars.items()},
    }
    for suffix, figure in figures.items():
        for fmt in FIGURE_FORMATS:
            path = out_dir / f"{stem}_{suffix}.{fmt}"
            figure.savefig(path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None)
            paths.append(path)
    return paths
