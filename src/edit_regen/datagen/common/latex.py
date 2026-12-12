"""The one paper-table printer: `booktabs` LaTeX floats from a frame of preformatted string cells.

Every table the notebooks print goes through `latex_table`; its look (diagonal corner header, bold headers,
font size, column padding, `table*`, `\\resizebox`, `\\multirow` group heads) is a `TableStyle`, so a notebook
defines one style and tweaks it with `dataclasses.replace`. `format_cells` turns a numeric frame into cells
with the best value per row (or column) in bold; `pivot_table_latex` chains the two for the common heatmap-shaped
pivot. `dim_rows` grays a row the table carries but does not want read like the rest. The table's own `% \\usepackage{...}` line names the packages the emitted markup needs.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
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
BEST_MIN: Final = "min"
BY_ROW: Final = "row"
BY_COLUMN: Final = "column"
Best = Literal["max", "min"]
Along = Literal["row", "column"]

NA_REP = "--"


def escape(text: object) -> str:
    """LaTeX-escape a label, leaving a cell that is already a math expression (`$...$`) alone."""
    text = str(text)
    if len(text) > 1 and text.startswith("$") and text.endswith("$"):
        return text
    return "".join(_ESCAPES.get(char, char) for char in text)


# Raw values (a surrogate, a gold value) may carry tabs and newlines, run to hundreds of characters, or hold scripts
# that pdflatex's `utf8` inputenc cannot set; `literal` folds, truncates and fences them.
_WHITESPACE = re.compile(r"\s+")
# Past Latin Extended-A the default T1 fonts have no glyphs (CJK, Cyrillic, ...): such runs go in a `CJK` environment.
_NON_LATIN_RUN = re.compile(r"[^\u0000-\u017f\u2000-\u206f]+")
CJK_PACKAGE: Final = "CJKutf8"
CJK_FONT: Final = "min"
# A full IPv6 address (39 characters) still fits.
LITERAL_MAX_CHARS: Final = 40


def literal(text: object, *, max_chars: int | None = LITERAL_MAX_CHARS) -> str:
    """A raw string value as a `\\texttt` cell pdflatex sets as written.

    Whitespace runs fold to one space, a value longer than `max_chars` is cut with `\\dots`, every special character
    is escaped (math-looking values included), and non-Latin runs are wrapped in `\\begin{CJK}{UTF8}{min}` (needs
    `CJKutf8`). The typewriter font keeps `--`, `<` and `>` literal.
    """
    folded = _WHITESPACE.sub(" ", str(text)).strip()
    cut = max_chars is not None and len(folded) > max_chars
    folded = folded[:max_chars].rstrip() if cut else folded
    pieces = []
    position = 0
    for match in _NON_LATIN_RUN.finditer(folded):
        pieces.append("".join(_ESCAPES.get(char, char) for char in folded[position:match.start()]))
        pieces.append(rf"\begin{{CJK}}{{UTF8}}{{{CJK_FONT}}}{match.group()}\end{{CJK}}")
        position = match.end()
    pieces.append("".join(_ESCAPES.get(char, char) for char in folded[position:]))
    ellipsis = r"\dots" if cut else ""
    return rf"\texttt{{{''.join(pieces)}{ellipsis}}}"


def bold(text: str) -> str:
    """Wrap already-escaped LaTeX in `\\textbf`; an empty cell stays empty."""
    return rf"\textbf{{{text}}}" if text else text


GRAY: Final = "gray"


def gray(text: str) -> str:
    """Wrap already-escaped LaTeX in `\\textcolor{gray}` (needs `xcolor`); an empty cell stays empty.

    The dimmed row of a table that carries a caveat: the number is printed, but it is not read like the others.
    """
    return rf"\textcolor{{{GRAY}}}{{{text}}}" if text else text


grey = gray  # Old name, kept for notebooks that call it directly.


@dataclass(frozen=True)
class TableStyle:
    """Layout of a printed table, independent of its content.

    `corner` puts `\\diagbox{row header}{column header}` in the top-left cell (needs `diagbox`); `size` is a
    font-size switch such as `\\small` (None for the surrounding size); `tabcolsep` a length for
    `\\setlength{\\tabcolsep}`; `value_align` the `tabular` alignment of every value column; `wide` emits a
    two-column `table*`; `fit_width` wraps the tabular in `\\resizebox{\\textwidth}{!}` (needs `graphicx`);
    `group_rules` separates consecutive first-index-level groups by a `\\midrule`; `multirow_groups` prints the
    group head as `\\multirow{n}{*}{head}` instead of on the first row only (needs `multirow`); `footer_rows`
    is the number of trailing summary rows (an average, a total) set off from the body by a `\\midrule`.
    """

    corner: tuple[str, str] | None = None
    bold_headers: bool = True
    size: str | None = r"\small"
    tabcolsep: str | None = "2pt"
    value_align: str = "c"
    position: str = "t"
    wide: bool = False
    fit_width: bool = True
    group_rules: bool = True
    multirow_groups: bool = False
    footer_rows: int = 0

    def packages(self) -> tuple[str, ...]:
        """LaTeX packages the emitted markup relies on, for the `% \\usepackage` hint."""
        return (
            "booktabs",
            *(("diagbox",) if self.corner else ()),
            *(("multirow",) if self.multirow_groups else ()),
            *(("graphicx",) if self.fit_width else ()),
        )


PAPER_STYLE = TableStyle()


def _as_tuples(index: pd.Index) -> list[tuple[object, ...]]:
    return [key if isinstance(key, tuple) else (key,) for key in index]


def _group_sizes(heads: Sequence[object]) -> list[int]:
    """Run lengths of consecutive equal first-level keys, one entry per row (the size of the row's group)."""
    sizes: list[int] = []
    start = 0
    for position in range(1, len(heads) + 1):
        if position == len(heads) or heads[position] != heads[start]:
            sizes += [position - start] * (position - start)
            start = position
    return sizes


def _column_group_lines(columns: pd.MultiIndex, n_index_levels: int, style: TableStyle, level: int = 0) -> list[str]:
    """One grouped header row of a multi-level column index: `\\multicolumn` group heads over `\\cmidrule`s.

    Consecutive columns sharing the prefix through `level` form one group; the index columns, and columns whose first level is
    empty (ungrouped leading columns), stay blank on this row.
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
        # An empty group head is an ungrouped leading column (a count, a threshold): no head, no rule over it.
        if head:
            cells.append(rf"\multicolumn{{{size}}}{{c}}{{{bold(head) if style.bold_headers else head}}}")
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
    column_format: str | None = None,
    escape_cells: bool = True,
    dim_rows: Collection[object] = (),
    style: TableStyle = PAPER_STYLE,
) -> str:
    """A `booktabs` table float from a frame of preformatted string cells.

    Index levels become leading columns whose headers are the index names (or `index_names`); a repeated
    first-level value is printed once per group. A multi-level column index prints each parent level as a
    `\\multicolumn` group row over `\\cmidrule`s and its last level as the header row. Headers and index cells
    are escaped; body cells only with `escape_cells`, so preformatted math or `\\textbf` survives.

    `dim_rows` holds the index keys (a scalar on a single-level index, a tuple on a `MultiIndex`) whose whole row
    -- head, index parts and cells -- is printed in `\\textcolor{gray}`: the rows a table carries for completeness
    but does not want read like the rest. `xcolor` is then needed alongside `style.packages()`.
    """
    row_keys = _as_tuples(frame.index)
    dimmed = {key if isinstance(key, tuple) else (key,) for key in dim_rows}
    n_levels = len(row_keys[0]) if row_keys else frame.index.nlevels
    grouped_columns = isinstance(frame.columns, pd.MultiIndex) and frame.columns.nlevels >= 2
    headers = [
        escape(name)
        for name in (index_names or [name or "" for name in frame.index.names])
    ]
    headers += [escape(column[-1] if grouped_columns else column) for column in frame.columns]
    if style.bold_headers:
        headers = [bold(header) for header in headers]
    if style.corner is not None:
        row_head, column_head = (escape(part) for part in style.corner)
        if style.bold_headers:
            row_head, column_head = bold(row_head), bold(column_head)
        headers[0] = rf"\diagbox{{{row_head}}}{{{column_head}}}"
    group_lines = [line for level in range(frame.columns.nlevels - 1)
                   for line in _column_group_lines(frame.columns, n_levels, style, level)] if grouped_columns else []
    body_format = column_format or "l" * n_levels + style.value_align * len(
        frame.columns
    )
    environment = "table*" if style.wide else "table"

    lines = [
        rf"\begin{{{environment}}}[{style.position}]",
        r"\centering",
    ]
    if caption is not None:
        lines.append(rf"\caption{{{caption}}}")
    if label is not None:
        lines.append(rf"\label{{{label}}}")
    if style.size is not None:
        lines.append(style.size)
    if style.tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{style.tabcolsep}}}")
    if style.fit_width:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines += [
        rf"\begin{{tabular}}{{{body_format}}}",
        r"\toprule",
        *group_lines,
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    heads = [key[0] for key in row_keys]
    sizes = _group_sizes(heads)
    grouped = n_levels > 1 or any(size > 1 for size in sizes)
    first_footer = len(row_keys) - style.footer_rows
    for position, (key, (_, row), size) in enumerate(
        zip(row_keys, frame.iterrows(), sizes, strict=True)
    ):
        new_group = position == 0 or key[0] != heads[position - 1]
        footer_rule = position == first_footer and 0 < position
        if footer_rule or (style.group_rules and grouped and new_group and position > 0):
            lines.append(r"\midrule")
        dim = key in dimmed
        head = escape(key[0]) if new_group else ""
        head = gray(head) if dim else head
        if style.multirow_groups and new_group and size > 1:
            head = rf"\multirow{{{size}}}{{*}}{{{head}}}"
        parts = [escape(part) for part in key[1:]]
        cells = [escape(value) if escape_cells else str(value) for value in row]
        if dim:
            parts, cells = [gray(part) for part in parts], [gray(cell) for cell in cells]
        lines.append(" & ".join([head, *parts, *cells]) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}" + ("}" if style.fit_width else ""),
        rf"\end{{{environment}}}",
    ]
    return "\n".join(lines)


def format_cells(
    frame: pd.DataFrame,
    *,
    float_fmt: str = "{:.3f}",
    na_rep: str = NA_REP,
    best: Best | None = None,
    along: Along = BY_ROW,
) -> pd.DataFrame:
    """Numeric frame -> string cells; with `best`, the max (or min) of every row (or column) is bold, ties included.

    The comparison runs on the printed value, so two numbers that round to the same text share the bold.
    """
    formatted = frame.map(
        lambda value: na_rep if pd.isna(value) else float_fmt.format(value)
    )
    if best is None:
        return formatted
    numeric = formatted.map(
        lambda text: float("nan") if text == na_rep else float(text)
    )
    axis = 1 if along == BY_ROW else 0
    extreme = (
        numeric.max(axis=axis, skipna=True)
        if best == BEST_MAX
        else numeric.min(axis=axis, skipna=True)
    )
    is_best = numeric.eq(extreme, axis=0 if along == BY_ROW else 1)
    return formatted.where(~is_best, formatted.map(bold))


def pivot_table_latex(
    frame: pd.DataFrame,
    *,
    caption: str | None = None,
    label: str | None = None,
    float_fmt: str = "{:.3f}",
    na_rep: str = NA_REP,
    best: Best | None = None,
    along: Along = BY_ROW,
    corner: tuple[str, str] | None = None,
    index_names: Sequence[str] | None = None,
    column_format: str | None = None,
    dim_rows: Collection[object] = (),
    style: TableStyle = PAPER_STYLE,
) -> str:
    """A numeric pivot (heatmap-shaped) rendered as LaTeX; `corner` is a shortcut for `replace(style, corner=...)`."""
    if corner is not None:
        style = replace(style, corner=corner)
    cells = format_cells(
        frame, float_fmt=float_fmt, na_rep=na_rep, best=best, along=along
    )
    return latex_table(
        cells,
        caption=caption,
        label=label,
        index_names=index_names,
        column_format=column_format,
        escape_cells=False,
        dim_rows=dim_rows,
        style=style,
    )


def print_tables(tables: Iterable[tuple[str, str]]) -> None:
    """Print `(heading, latex)` pairs with a separator, for inline notebook output."""
    for heading, table in tables:
        print(f"% ===== {heading} =====")
        print(table)
        print()
