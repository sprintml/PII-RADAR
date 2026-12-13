"""How much of the original PII is still in PII-RADAR's output unmodified, per kind.

The original stays in the text two ways:

- the gold span is left as it was (`radar.KEPT`): the value track's leak, which the span eval counts and the
  conditioning check -- it reads replaced spans only -- never sees;
- the span is replaced, but the surrogate repeats part of the original verbatim (`Varga Antonva` for `Varga Éva`,
  `42921 3456 7890 1234` for `4921 3456 7890 1234`), because PII-RADAR's edit covered only part of the span.

`verbatim_share` measures the second: the share of the original's letters and digits (case and Latin diacritics
folded, as `radar_provenance` reads them) that the surrogate repeats in pieces of `radar_provenance.MIN_PIECE` or
more characters, each character of the surrogate counted once (`copied_characters`). All of the original means every
one of its characters is there: the original inside a longer surrogate, or with a character inserted. A surrogate that is a fragment of an original in a script where one character is a syllable (`刘`
of `刘国强`) counts whatever its length. Short pieces also recur by chance -- three digits of two phone numbers, the
month of two dates -- so every share has a control: the same surrogate read against the original of a span of the
same kind and benchmark in another document.

The outcome counts come from the span eval's `radar` counters (`eval.radar_outcome_frame`), so the shares of a kind
add up over every gold span the eval reads: left as it was, replaced (regenerated or a placeholder), removed, or
ambiguous (no surrogate recovered).
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..common.plot_utils import FIGURE_SIZE_TWOCOL_IN
from . import radar_conditioning as rc
from . import radar_provenance as rp
from . import replaced_spans as rs
from . import surrogate_outcomes as so
from .eval import radar_outcome_frame
from .radar import AMBIGUOUS, KEPT, PLACEHOLDER, REGENERATED, REMOVED

WHOLE: Final = "whole"
MOST: Final = "most"
SOME: Final = "some"
NONE: Final = "none"
LEVELS: Final = (WHOLE, MOST, SOME, NONE)
COPY_LEVELS: Final = (WHOLE, MOST, SOME)
LEVEL_NAMES: Mapping[str, str] = MappingProxyType(
    {
        WHOLE: "All of the original",
        MOST: "Half of the original or more",
        SOME: "Less than half of the original",
        NONE: "None of the original",
    }
)
# A surrogate repeating this share of the original or more holds most of it.
MOST_SHARE: Final = 0.5

# The figure draws the copies of half of the original or more: less than half is mostly the control's share (a
# shared mail domain, three digits in common), so only the table carries it.
FIGURE_LEVELS: Final = (WHOLE, MOST)
# Two steps of one ramp, darker for more of the original; they passed the dataviz palette validator on the light
# surface (adjacent CVD Delta E 16.7).
LEVEL_COLORS: Mapping[str, str] = MappingProxyType({WHOLE: "#7F2704", MOST: "#D94801"})
KEPT_COLOR: Final = LEVEL_COLORS[WHOLE]
CHANCE_NAME: Final = "Chance: another document's original"
CHANCE_STYLE: Final = MappingProxyType({"color": "black", "marker": "_", "s": 90, "linewidths": 1.2, "zorder": 3})

VERBATIM_SHARE: Final = "verbatim_share"
VERBATIM: Final = "verbatim"
CONTROL_SHARE: Final = "control_verbatim_share"
CONTROL: Final = "control_verbatim"
CELL: Final = (rs.BENCHMARK, rs.LABEL)
# How many neighbours of the shuffled cell a span tries for a control from another document.
MAX_PARTNER_TRIES: Final = 8

# Kind table columns: shares of gold spans, then shares of replaced spans.
OUTCOMES: Final = (KEPT, REGENERATED, PLACEHOLDER, REMOVED, AMBIGUOUS)
REPLACED_OUTCOMES: Final = (REGENERATED, PLACEHOLDER)
GOLD_SPANS: Final = "gold_spans"
REPLACED: Final = "replaced"
REPLACED_SPANS: Final = "replaced_spans"
COUNTED_SPANS: Final = "counted_replaced_spans"
MEAN_SHARE: Final = "mean_verbatim_share"
ANY_COPY: Final = "any"
HALF_OR_MORE: Final = "half_or_more"
ORIGINAL_LEFT: Final = "original_left"
CONTROL_PREFIX: Final = "control_"
FIGURE_FORMATS: Final = ("pdf", "png")
PNG_DPI: Final = 300
# Kinds PII-RADAR claims that the conditioning check does not read, so `radar_conditioning` names no table row for them.
KIND_NAMES: Mapping[str, str] = MappingProxyType({"BUILDING_NUMBER": "Building number"})


def kind_name(kind: str) -> str:
    """`radar_conditioning.kind_name`, with the kinds only this module reads."""
    return KIND_NAMES.get(kind) or rc.kind_name(kind)


def _free_runs(used: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_used in enumerate([*used, True]):
        if not is_used and start is None:
            start = index
        elif is_used and start is not None:
            runs.append((start, index))
            start = None
    return runs


def copied_characters(source: str, text: str, *, min_piece: int = rp.MIN_PIECE) -> int:
    """The characters of `source` that `text` repeats verbatim: a greedy tiling by the longest piece, `min_piece` or
    more characters, that a free run of `source` shares with a free run of `text`. Each character of either is used
    once, so a surrogate that dropped a digit cannot cover it with a neighbour's; pieces may come in any order."""
    used_source, used_text = [False] * len(source), [False] * len(text)
    copied = 0
    while True:
        best: tuple[int, int, int] | None = None  # (size, start in source, start in text)
        for source_start, source_end in _free_runs(used_source):
            if source_end - source_start < min_piece:
                continue
            for text_start, text_end in _free_runs(used_text):
                if text_end - text_start < min_piece:
                    continue
                matcher = difflib.SequenceMatcher(
                    None, source[source_start:source_end], text[text_start:text_end], autojunk=False
                )
                match = matcher.find_longest_match()
                if match.size >= min_piece and (best is None or match.size > best[0]):
                    best = (match.size, source_start + match.a, text_start + match.b)
        if best is None:
            return copied
        size, source_at, text_at = best
        used_source[source_at : source_at + size] = [True] * size
        used_text[text_at : text_at + size] = [True] * size
        copied += size


def verbatim_share(original: object, surrogate: object, *, min_piece: int = rp.MIN_PIECE) -> float:
    """The share of the original's letters and digits the surrogate repeats verbatim (`copied_characters`, and see
    the module docstring); NaN for an original with none."""
    source = rp.normalized(original)
    text = rp.normalized(surrogate)
    if not source:
        return float("nan")
    if text and text != source and text in source and not text.isascii():
        return len(text) / len(source)
    return copied_characters(source, text, min_piece=min_piece) / len(source)


def level(share: float) -> str:
    """The `LEVELS` key of a verbatim share; an unreadable (NaN) share reads as none."""
    if not share > 0:
        return NONE
    if share >= 1.0:
        return WHOLE
    return MOST if share >= MOST_SHARE else SOME


def control_partners(
    frame: pd.DataFrame, *, by: Sequence[str] = CELL, seed: int = rc.SEED, tries: int = MAX_PARTNER_TRIES
) -> np.ndarray:
    """Per row, the position of a row of the same cell from another document (-1 where none is found): the next row
    of the cell in a seeded shuffle, else the one after, up to `tries` rows on."""
    rng = np.random.default_rng(seed)
    partners = np.full(len(frame), -1, dtype=np.int64)
    records = frame[rs.RECORD_ID].to_numpy()
    for positions in frame.groupby(list(by), sort=False).indices.values():
        order = rng.permutation(positions)
        for shift in range(1, min(tries, len(order) - 1) + 1):
            candidates = np.roll(order, -shift)
            free = (partners[order] < 0) & (records[candidates] != records[order])
            partners[order[free]] = candidates[free]
    return partners


def copies_frame(spans: pd.DataFrame, *, seed: int = rc.SEED) -> pd.DataFrame:
    """`spans` (replaced spans) with the share of each original its surrogate repeats verbatim and its level, and the
    same read against another document's original of the cell (`control_partners`) as the control."""
    frame = spans.reset_index(drop=True)
    golds, surrogates = frame[rs.GOLD].to_numpy(), frame[rs.SURROGATE].to_numpy()
    shares = [verbatim_share(gold, surrogate) for gold, surrogate in zip(golds, surrogates, strict=True)]
    partners = control_partners(frame, seed=seed)
    controls = [
        verbatim_share(golds[partner], surrogate) if partner >= 0 else float("nan")
        for partner, surrogate in zip(partners, surrogates, strict=True)
    ]
    return frame.assign(
        **{
            VERBATIM_SHARE: shares,
            VERBATIM: [level(share) for share in shares],
            CONTROL_SHARE: controls,
            CONTROL: [
                level(share) if partner >= 0 else None for share, partner in zip(controls, partners, strict=True)
            ],
        }
    )


def outcome_counts(results: Iterable[Mapping[str, object]], *, kinds: Sequence[str]) -> pd.DataFrame:
    """Gold spans per (benchmark, kind) and eval outcome (`OUTCOMES` columns), over the results' files."""
    frame = radar_outcome_frame(results)
    frame = frame[frame[rs.LABEL].isin(kinds)]
    counts = frame.pivot_table(
        index=[rs.BENCHMARK, rs.LABEL], columns="outcome", values="count", aggfunc="sum", fill_value=0
    )
    counts = counts.reindex(columns=list(OUTCOMES), fill_value=0)
    counts.columns.name = None
    return counts.astype(int)


def _check_counts(copies: pd.DataFrame, counts: pd.DataFrame) -> None:
    """The replaced spans must be the eval's own: as many per cell as it counted regenerated or placeholder."""
    replaced = copies.groupby([rs.BENCHMARK, rs.LABEL]).size()
    expected = counts[list(REPLACED_OUTCOMES)].sum(axis=1)
    cells = replaced.index.union(expected.index)
    differ = replaced.reindex(cells, fill_value=0) != expected.reindex(cells, fill_value=0)
    if differ.any():
        raise ValueError(f"Replaced spans differ from the eval's counts in {list(cells[differ.to_numpy()])}")


def kind_table(copies: pd.DataFrame, counts: pd.DataFrame, *, kinds: Sequence[str]) -> pd.DataFrame:
    """Per kind, and pooled (`radar_conditioning.ALL_KINDS`) last:

    - `GOLD_SPANS` and the share of them per eval outcome (`KEPT` = left as it was), `REPLACED` for regenerated or
      a placeholder together;
    - `REPLACED_SPANS` and, among them, the share per copy level (`WHOLE`, `MOST`, `SOME`), any copy at all
      (`ANY_COPY`), each also read on the control (`CONTROL_PREFIX`), and the mean verbatim share;
    - `HALF_OR_MORE`, replaced spans with half of the original verbatim or more, and `ORIGINAL_LEFT`, those plus the
      spans left as they were, as shares of the gold spans.
    """
    by_kind = counts.groupby(level=rs.LABEL).sum()
    by_kind.loc[rc.ALL_KINDS] = by_kind.sum()
    index = [*[kind for kind in kinds if kind in by_kind.index], rc.ALL_KINDS]
    by_kind = by_kind.reindex(index, fill_value=0)
    gold = by_kind.sum(axis=1)
    table = pd.DataFrame({GOLD_SPANS: gold}, index=pd.Index(index, name=rs.LABEL))
    for outcome in OUTCOMES:
        table[outcome] = by_kind[outcome] / gold
    table[REPLACED] = table[list(REPLACED_OUTCOMES)].sum(axis=1)
    pooled = pd.concat([copies, copies.assign(**{rs.LABEL: rc.ALL_KINDS})], ignore_index=True)
    groups = pooled.groupby(rs.LABEL)
    table[REPLACED_SPANS] = groups.size().reindex(index, fill_value=0)
    for prefix, column in (("", VERBATIM), (CONTROL_PREFIX, CONTROL)):
        shares = pd.crosstab(pooled[rs.LABEL], pooled[column], normalize="index")
        shares = shares.reindex(index=index, columns=list(LEVELS), fill_value=0.0)
        for copy_level in COPY_LEVELS:
            table[f"{prefix}{copy_level}"] = shares[copy_level]
        table[f"{prefix}{ANY_COPY}"] = shares[list(COPY_LEVELS)].sum(axis=1)
    table[MEAN_SHARE] = groups[VERBATIM_SHARE].mean().reindex(index)
    table[HALF_OR_MORE] = (table[WHOLE] + table[MOST]) * table[REPLACED_SPANS] / gold
    table[ORIGINAL_LEFT] = table[KEPT] + table[HALF_OR_MORE]
    return table


def cells(table: pd.DataFrame, *, name: Callable[[str], str] = kind_name) -> pd.DataFrame:
    """String cells of a `kind_table` in %: the copy levels with their control in brackets."""

    def percent(share: float) -> str:
        return "" if pd.isna(share) else f"{so.PERCENT * share:.1f}"

    shown = pd.DataFrame(index=pd.Index([name(kind) for kind in table.index], name="kind"))
    shown["Gold spans"] = [f"{int(n):,d}" for n in table[GOLD_SPANS]]
    shown["Left as it was"] = [percent(share) for share in table[KEPT]]
    shown["Replaced"] = [percent(share) for share in table[REPLACED]]
    for copy_level in (*COPY_LEVELS, ANY_COPY):
        heading = "Any of the original" if copy_level == ANY_COPY else LEVEL_NAMES[copy_level]
        shown[f"Replaced: {heading.lower()} (chance)"] = [
            f"{percent(share)} ({percent(control)})"
            for share, control in zip(table[copy_level], table[f"{CONTROL_PREFIX}{copy_level}"])
        ]
    shown["Left whole or half or more of it, % of gold"] = [percent(share) for share in table[ORIGINAL_LEFT]]
    return shown


def plot_kinds(table: pd.DataFrame, *, name: Callable[[str], str] = kind_name) -> Figure:
    """Two panels per kind: the gold spans left as they were, and the replaced spans whose surrogate repeats half of
    the original or more verbatim (`FIGURE_LEVELS`, stacked), with the control's share as a tick."""
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(FIGURE_SIZE_TWOCOL_IN[0], 2 * rc.PANEL_HEIGHT_IN), sharex=True, layout="constrained"
    )
    positions = np.arange(len(table))
    top.bar(positions, so.PERCENT * table[KEPT], width=rc.BAR_WIDTH, color=KEPT_COLOR, **so.BAR_EDGE)
    top.set_ylabel("Left as it was\n(% of gold spans)")
    stacked = np.zeros(len(table))
    for copy_level in FIGURE_LEVELS:
        share = so.PERCENT * table[copy_level].to_numpy()
        bottom.bar(
            positions,
            share,
            width=rc.BAR_WIDTH,
            bottom=stacked,
            color=LEVEL_COLORS[copy_level],
            label=LEVEL_NAMES[copy_level],
            **so.BAR_EDGE,
        )
        stacked = stacked + share
    chance = so.PERCENT * sum(table[f"{CONTROL_PREFIX}{copy_level}"] for copy_level in FIGURE_LEVELS).to_numpy()
    bottom.scatter(positions, chance, label=CHANCE_NAME, **CHANCE_STYLE)
    bottom.set_ylabel("Replaced, half of the original\nor more verbatim (% of replaced)")
    for ax in (top, bottom):
        if rc.ALL_KINDS in table.index:
            ax.axvline(list(table.index).index(rc.ALL_KINDS) - 0.5, **so.GOLD_RULE_STYLE)
        ax.set_axisbelow(True)
        ax.grid(False)
        ax.yaxis.grid(True, linewidth=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(bottom=0)
    bottom.set_xticks(positions)
    bottom.set_xticklabels([name(kind) for kind in table.index], rotation=so.TICK_ROTATION, ha="right")
    bottom.set_xlim(-0.6, len(table) - 0.4)
    handle_by_label = dict(zip(*reversed(bottom.get_legend_handles_labels()), strict=True))
    labels = [*[LEVEL_NAMES[copy_level] for copy_level in FIGURE_LEVELS], CHANCE_NAME]
    # Outside the axes, so the constrained layout makes room for it rather than narrowing the panels.
    figure.legend(
        [handle_by_label[label] for label in labels], labels, loc="outside upper center", ncol=2, frameon=False
    )
    return figure


def examples(
    copies: pd.DataFrame,
    *,
    levels: Sequence[str] = (WHOLE, MOST),
    per_kind: int = 2,
    seed: int = rc.SEED,
    kinds: Sequence[str] | None = None,
) -> pd.DataFrame:
    """A few replaced spans per kind whose surrogate repeats the original at `levels`, most of it first."""
    picked = copies[copies[VERBATIM].isin(levels)]
    if kinds is not None:
        picked = picked[picked[rs.LABEL].isin(kinds)]
    picked = picked.sample(frac=1.0, random_state=seed).sort_values(VERBATIM_SHARE, ascending=False, kind="stable")
    return picked.groupby(rs.LABEL, sort=False).head(per_kind).reset_index(drop=True)


@dataclass(frozen=True)
class Copies:
    """The replaced spans with their verbatim shares, the outcome counts, the kind table and its figure."""

    frame: pd.DataFrame
    counts: pd.DataFrame
    table: pd.DataFrame
    figure: Figure


def build(
    spans: pd.DataFrame, results: Iterable[Mapping[str, object]], *, kinds: Sequence[str], seed: int = rc.SEED
) -> Copies:
    """The copies of one rewriter: `spans` its replaced spans inside `kinds`, `results` its span-eval results."""
    spans = spans[spans[rs.LABEL].isin(kinds)]
    copies = copies_frame(spans, seed=seed)
    counts = outcome_counts(results, kinds=kinds)
    _check_counts(copies, counts)
    table = kind_table(copies, counts, kinds=kinds)
    return Copies(frame=copies, counts=counts, table=table, figure=plot_kinds(table))


def write(copies: Copies, out_dir: Path, *, stem: str) -> list[Path]:
    """The kind table, the outcome counts and the figure under `out_dir`; the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, frame in (("by_kind", copies.table), ("outcome_counts", copies.counts)):
        path = out_dir / f"{stem}_{suffix}.csv"
        frame.to_csv(path)
        paths.append(path)
    for fmt in FIGURE_FORMATS:
        path = out_dir / f"{stem}_bars.{fmt}"
        copies.figure.savefig(path, bbox_inches="tight", dpi=PNG_DPI if fmt == "png" else None)
        paths.append(path)
    return paths
