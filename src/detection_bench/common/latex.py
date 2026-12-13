"""The one paper-table printer: `booktabs` LaTeX floats from a frame of preformatted string cells.

`latex_table` prints a table in a `TableStyle` (a notebook tweaks one with `dataclasses.replace`); `format_cells`
turns a numeric frame into cells, optionally with the best value of every row in bold.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import pandas as pd

# `_` and `%` appear in every scrubber name (privacy_filter) and metric name (tpr@1%fpr).
_ESCAPES: Mapping[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

BEST_MAX: Final = "max"
Best = Literal["max"]

NA_REP = "--"
FLOAT_FORMAT: Final = "{:.3f}"


def _escape_chars(text: str) -> str:
    return "".join(_ESCAPES.get(char, char) for char in text)


def escape(text: object) -> str:
    """LaTeX-escape a label, leaving a cell that is already a math expression (`$...$`) alone."""
    text = str(text)
    if len(text) > 1 and text.startswith("$") and text.endswith("$"):
        return text
    return _escape_chars(text)


# Raw values (a surrogate, a gold value) may carry tabs and newlines, run to hundreds of characters, or hold scripts
# that pdflatex's `utf8` inputenc cannot set; `literal` folds, truncates and fences them.
_WHITESPACE = re.compile(r"\s+")
# Past Latin Extended-A the default T1 fonts have no glyphs (CJK, Cyrillic, ...): such runs go in a `CJK` environment.
_NON_LATIN_RUN = re.compile(r"[^\u0000-\u017f\u2000-\u206f]+")
CJK_PACKAGE: Final = "CJKutf8"
CJK_FONT: Final = "min"
# A full IPv6 address (39 characters) still fits.
LITERAL_MAX_CHARS: Final = 40


def literal(text: object) -> str:
    """A raw string value as a `\\texttt` cell pdflatex sets as written.

    Whitespace runs fold to one space, a value longer than `LITERAL_MAX_CHARS` is cut with `\\dots`, every special
    character is escaped (math-looking values included), and non-Latin runs are wrapped in `\\begin{CJK}{UTF8}{min}`
    (needs `CJKutf8`). The typewriter font keeps `--`, `<` and `>` literal.
    """
    folded = _WHITESPACE.sub(" ", str(text)).strip()
    cut = len(folded) > LITERAL_MAX_CHARS
    if cut:
        folded = folded[:LITERAL_MAX_CHARS].rstrip()
    pieces = []
    position = 0
    for match in _NON_LATIN_RUN.finditer(folded):
        pieces.append(_escape_chars(folded[position:match.start()]))
        pieces.append(rf"\begin{{CJK}}{{UTF8}}{{{CJK_FONT}}}{match.group()}\end{{CJK}}")
        position = match.end()
    pieces.append(_escape_chars(folded[position:]))
    ellipsis = r"\dots" if cut else ""
    return rf"\texttt{{{''.join(pieces)}{ellipsis}}}"


def bold(text: str) -> str:
    """Wrap already-escaped LaTeX in `\\textbf`; an empty cell stays empty."""
    return rf"\textbf{{{text}}}" if text else text


def grey(text: str) -> str:
    """Wrap already-escaped LaTeX in `\\textcolor{gray}` (needs `xcolor`); an empty cell stays empty."""
    return rf"\textcolor{{gray}}{{{text}}}" if text else text


@dataclass(frozen=True)
class TableStyle:
    """Layout of a printed table, independent of its content.

    Every table is a `[t]` float in `\\small` with a 2pt `\\tabcolsep`, bold headers, fitted to the text width by
    `\\resizebox` (needs `graphicx`), consecutive first-index-level groups parted by a `\\midrule`. `corner` puts
    `\\diagbox{row header}{column header}` in the top-left cell (needs `diagbox`); `value_align` is the `tabular`
    alignment of every value column; `wide` emits a two-column `table*`; `multirow_groups` prints the group head as
    `\\multirow{n}{*}{head}` instead of on the first row only (needs `multirow`).
    """

    corner: tuple[str, str] | None = None
    value_align: str = "c"
    wide: bool = False
    multirow_groups: bool = False


PAPER_STYLE = TableStyle()


def _as_tuple(key: object) -> tuple[object, ...]:
    return key if isinstance(key, tuple) else (key,)


def _group_sizes(heads: Sequence[object]) -> list[int]:
    """Run lengths of consecutive equal first-level keys, one entry per row (the size of the row's group)."""
    sizes: list[int] = []
    start = 0
    for position in range(1, len(heads) + 1):
        if position == len(heads) or heads[position] != heads[start]:
            sizes += [position - start] * (position - start)
            start = position
    return sizes


def _column_group_lines(columns: pd.MultiIndex, n_index_levels: int, level: int) -> list[str]:
    """One grouped header row of a multi-level column index: bold `\\multicolumn` group heads over `\\cmidrule`s.

    Consecutive columns sharing the prefix through `level` form one group; the index columns, and columns whose
    group head is empty (ungrouped leading columns: a count, a threshold), stay blank on this row.
    """
    heads = [key[:level + 1] for key in columns]
    sizes = _group_sizes(heads)
    cells = [""] * n_index_levels
    rules = []
    position = 0
    while position < len(heads):
        size = sizes[position]
        head = escape(heads[position][-1])
        start = n_index_levels + position + 1
        if head:
            cells.append(rf"\multicolumn{{{size}}}{{c}}{{{bold(head)}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + size - 1}}}")
        else:
            cells.extend([""] * size)
        position += size
    return [" & ".join(cells) + r" \\", "".join(rules)]


def latex_table(
    frame: pd.DataFrame,
    *,
    caption: str | None = None,
    label: str | None = None,
    index_names: Sequence[str] | None = None,
    escape_cells: bool = True,
    style: TableStyle = PAPER_STYLE,
) -> str:
    """A `booktabs` table float from a frame of preformatted string cells.

    Index levels become leading columns whose headers are the index names (or `index_names`); a repeated
    first-level value is printed once per group. A multi-level column index prints each parent level as a
    `\\multicolumn` group row over `\\cmidrule`s and its last level as the header row. Headers and index cells
    are escaped; body cells only with `escape_cells`, so preformatted math or `\\textbf` survives.
    """
    row_keys = [_as_tuple(key) for key in frame.index]
    n_levels = len(row_keys[0]) if row_keys else frame.index.nlevels
    grouped_columns = isinstance(frame.columns, pd.MultiIndex) and frame.columns.nlevels >= 2
    headers = [bold(escape(name)) for name in (index_names or [name or "" for name in frame.index.names])]
    headers += [bold(escape(column[-1] if grouped_columns else column)) for column in frame.columns]
    if style.corner is not None:
        row_head, column_head = (bold(escape(part)) for part in style.corner)
        headers[0] = rf"\diagbox{{{row_head}}}{{{column_head}}}"
    group_lines = []
    if grouped_columns:
        for level in range(frame.columns.nlevels - 1):
            group_lines += _column_group_lines(frame.columns, n_levels, level)
    body_format = "l" * n_levels + style.value_align * len(frame.columns)
    environment = "table*" if style.wide else "table"

    lines = [rf"\begin{{{environment}}}[t]", r"\centering"]
    if caption is not None:
        lines.append(rf"\caption{{{caption}}}")
    if label is not None:
        lines.append(rf"\label{{{label}}}")
    lines += [
        r"\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{body_format}}}",
        r"\toprule",
        *group_lines,
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    heads = [key[0] for key in row_keys]
    sizes = _group_sizes(heads)
    grouped = n_levels > 1 or any(size > 1 for size in sizes)
    for position, (key, (_, row), size) in enumerate(zip(row_keys, frame.iterrows(), sizes, strict=True)):
        new_group = position == 0 or key[0] != heads[position - 1]
        if grouped and new_group and position > 0:
            lines.append(r"\midrule")
        head = escape(key[0]) if new_group else ""
        if style.multirow_groups and new_group and size > 1:
            head = rf"\multirow{{{size}}}{{*}}{{{head}}}"
        parts = [escape(part) for part in key[1:]]
        cells = [escape(value) if escape_cells else str(value) for value in row]
        lines.append(" & ".join([head, *parts, *cells]) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        rf"\end{{{environment}}}",
    ]
    return "\n".join(lines)


def format_cells(frame: pd.DataFrame, *, best: Best | None = None) -> pd.DataFrame:
    """Numeric frame -> three-decimal string cells; with `best`, the max of every row is bold, ties included.

    The comparison runs on the printed value, so two numbers that round to the same text share the bold.
    """
    formatted = frame.map(lambda value: NA_REP if pd.isna(value) else FLOAT_FORMAT.format(value))
    if best is None:
        return formatted
    numeric = formatted.map(lambda text: float("nan") if text == NA_REP else float(text))
    is_best = numeric.eq(numeric.max(axis=1), axis=0)
    return formatted.where(~is_best, formatted.map(bold))
