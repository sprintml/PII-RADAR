"""The surrogate-quality scorecard: one row per (benchmark, rewriter), the supporting rates side by side.

The shape validity of the surrogates (`validity`), their variety (`variety`: distinct ratio, top-10 share), the
near-copy share of the regenerated spans (`paired.COUNT_COLUMNS`) and the cross-field coherence rates
(`coherence`). Per-kind numbers are averaged over the kinds in scope with at least `MIN_SUPPORT` spans; the
near-copy share is pooled over spans. `average_scorecard` averages the benchmarks. The regex ladder is reported on
its own (`blind_mia.regex_ladder`), not as a scorecard column.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import MappingProxyType

import pandas as pd

from ..common.latex import NA_REP, PAPER_STYLE, TableStyle, bold, latex_table
from .coherence import (
    COHERENCE_COLUMNS,
    CONSISTENCY,
    NAME_EMAIL_LINK,
    NAME_EMAIL_LINK_GOLD,
    PHONE_REGION_KEPT,
)

MIN_SUPPORT = 50
KEYS = ("benchmark", "scrubber")
VALID_RATE = "valid_rate"
DISTINCT_RATIO = "distinct_ratio"
TOP10_SHARE = "top10_share"
NEAR_COPY_SHARE = "near_copy_share"
SCORECARD_COLUMNS = (
    VALID_RATE,
    DISTINCT_RATIO,
    TOP10_SHARE,
    NEAR_COPY_SHARE,
    CONSISTENCY,
    NAME_EMAIL_LINK,
    NAME_EMAIL_LINK_GOLD,
    PHONE_REGION_KEPT,
)
# Plain text: `latex_table` escapes headers, so the direction of every ranked column goes in the caption instead.
HEADERS = MappingProxyType(
    {
        VALID_RATE: "Valid",
        DISTINCT_RATIO: "Distinct",
        TOP10_SHARE: "Top-10",
        NEAR_COPY_SHARE: "Near-copy",
        CONSISTENCY: "Consistent",
        NAME_EMAIL_LINK: "Name-mail",
        NAME_EMAIL_LINK_GOLD: "Name-mail (gold)",
        PHONE_REGION_KEPT: "Region kept",
    }
)
LOWER_IS_BETTER = frozenset({TOP10_SHARE, NEAR_COPY_SHARE})
# Reference columns: informative, never a competition.
UNRANKED = frozenset({NAME_EMAIL_LINK_GOLD})
AVERAGE_ROW = "Average"


def kind_means(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    support: str | None = "n",
    min_support: int = MIN_SUPPORT,
) -> pd.DataFrame:
    """Mean of `columns` over the kinds of every (benchmark, scrubber); rows under `min_support` spans are left out."""
    kept = frame if support is None else frame.loc[frame[support] >= min_support]
    return kept.groupby(list(KEYS))[list(columns)].mean()


def near_copy_pooled(pair_counts: pd.DataFrame) -> pd.Series:
    """Near-copies over regenerated spans per (benchmark, scrubber), pooled over kinds."""
    sums = pair_counts.groupby(level=list(KEYS))[["near_copy", "regenerated"]].sum()
    return (sums.near_copy / sums.regenerated.where(sums.regenerated > 0)).rename(
        NEAR_COPY_SHARE
    )


def scorecard(
    *,
    validity_df: pd.DataFrame,
    variety_df: pd.DataFrame,
    pair_counts: pd.DataFrame,
    coherence_df: pd.DataFrame,
    min_support: int = MIN_SUPPORT,
) -> pd.DataFrame:
    """One row per (benchmark, scrubber) with `SCORECARD_COLUMNS`.

    `validity_df` and `variety_df` are the per-file frames of `validity.validity_frame` / `variety.variety_frame`
    with display scrubber names; `pair_counts` is `PairedCells.pair_counts`; `coherence_df` is
    `coherence.coherence_frame`'s output.
    """
    parts = [
        kind_means(validity_df, (VALID_RATE,), min_support=min_support),
        kind_means(variety_df, (DISTINCT_RATIO, TOP10_SHARE), min_support=min_support),
        near_copy_pooled(pair_counts),
        coherence_df.set_index(list(KEYS))[
            [column for column in COHERENCE_COLUMNS if column in SCORECARD_COLUMNS]
        ],
    ]
    card = pd.concat(parts, axis=1, join="outer")
    return card.reindex(columns=list(SCORECARD_COLUMNS)).sort_index()


def average_scorecard(card: pd.DataFrame) -> pd.DataFrame:
    """Mean of every column over the benchmarks a scrubber has a row for."""
    return card.groupby(level="scrubber").mean()


def scorecard_cells(card: pd.DataFrame, *, float_fmt: str = "{:.3f}") -> pd.DataFrame:
    """String cells with the best value of every ranked column in bold (ties included), NaN as `--`."""
    cells = card.map(
        lambda value: NA_REP if pd.isna(value) else float_fmt.format(value)
    )
    for column in card.columns:
        if column in UNRANKED or card[column].isna().all():
            continue
        printed = cells[column].where(cells[column] != NA_REP).astype(float)
        best = printed.min() if column in LOWER_IS_BETTER else printed.max()
        cells[column] = cells[column].where(printed != best, cells[column].map(bold))
    return cells.rename(columns=dict(HEADERS))


def scorecard_tables(
    card: pd.DataFrame,
    *,
    benchmark_name: Callable[[str], str],
    scrubber_order: Sequence[str],
    tag: str = "surrogate-quality",
    style: TableStyle = PAPER_STYLE,
) -> list[tuple[str, str]]:
    """One LaTeX table per benchmark (scrubber rows) and one for the benchmark average, as `(heading, latex)`."""
    definition = (
        "Valid: surrogates shaped like the kind; Distinct: distinct surrogates per span; Top-10: share of spans on "
        "the ten most frequent surrogates; Near-copy: regenerated spans within the calibrated distance of the "
        "original; Consistent: repeated values with one surrogate per document; Name$\\to$mail: documents whose "
        "surrogate e-mail carries a surrogate name (gold: the same on the originals); Region kept: phones keeping "
        "the original's country prefix. Lower is better for Top-10 and Near-copy, higher for the rest; best per "
        "column in bold. Per-kind columns average the kinds in scope."
    )
    tables = []
    for benchmark, sub in card.groupby(level="benchmark", sort=False):
        block = sub.droplevel("benchmark")
        block = block.reindex(
            index=[name for name in scrubber_order if name in block.index]
        )
        tables.append(
            (
                f"{tag} / {benchmark}",
                latex_table(
                    scorecard_cells(block),
                    index_names=["Scrubber"],
                    caption=f"Surrogate quality on {benchmark_name(benchmark)}. {definition}",
                    label=f"tab:{tag}-{benchmark.replace('_', '-')}",
                    escape_cells=False,
                    style=style,
                ),
            )
        )
    average = average_scorecard(card)
    average = average.reindex(
        index=[name for name in scrubber_order if name in average.index]
    )
    tables.append(
        (
            f"{tag} / average",
            latex_table(
                scorecard_cells(average),
                index_names=["Scrubber"],
                caption=f"Surrogate quality averaged over the benchmarks a scrubber was run on. {definition}",
                label=f"tab:{tag}-average",
                escape_cells=False,
                style=style,
            ),
        )
    )
    return tables
