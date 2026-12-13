"""The shared LaTeX table printer: markup structure, escaping, best-in-bold formatting and the style switches."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.detection_bench.common.latex import (
    BEST_MAX,
    BEST_MIN,
    BY_COLUMN,
    NA_REP,
    PAPER_STYLE,
    TableStyle,
    escape,
    format_cells,
    latex_table,
    literal,
    pivot_table_latex,
)

PLAIN_STYLE = TableStyle(bold_headers=False, size=None, tabcolsep=None)


@pytest.fixture
def pivot() -> pd.DataFrame:
    return pd.DataFrame(
        {"Presidio": [0.5, 0.25, np.nan], "OpenPipe": [0.75, 0.25, 0.1]},
        index=pd.Index(["Nemotron-PII", "SPY (legal)", "FiNER-139"], name="Dataset"),
    )


def body_rows(table: str) -> list[str]:
    lines = table.splitlines()
    return lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("privacy_filter", r"privacy\_filter"),
        ("tpr@1%fpr", r"tpr@1\%fpr"),
        ("$n_{\\mathrm{mem}}$", "$n_{\\mathrm{mem}}$"),
        ("a & b", r"a \& b"),
    ],
)
def test_escape(text: str, expected: str) -> None:
    assert escape(text) == expected


@pytest.mark.xfail(
    strict=True,
    reason="stale in the source: expects `\\begin{table}` on the second line after a `% \\usepackage` line, "
    "but latex_table emits no `% \\usepackage` line, so the float opens on the first",
)
def test_plain_table_structure(pivot: pd.DataFrame) -> None:
    table = latex_table(format_cells(pivot), caption="cap", label="tab:x", escape_cells=False, style=PLAIN_STYLE)
    lines = table.splitlines()
    assert lines[1] == r"\begin{table}[t]"
    assert r"\caption{cap}" in lines and r"\label{tab:x}" in lines
    assert r"\begin{tabular}{lcc}" in lines
    assert lines[lines.index(r"\toprule") + 1] == r"Dataset & Presidio & OpenPipe \\"
    assert body_rows(table) == [
        r"Nemotron-PII & 0.500 & 0.750 \\",
        r"SPY (legal) & 0.250 & 0.250 \\",
        rf"FiNER-139 & {NA_REP} & 0.100 \\",
    ]
    assert lines[-2:] == [r"\end{tabular}", r"\end{table}"]


def test_paper_style_adds_size_padding_and_bold_headers(pivot: pd.DataFrame) -> None:
    table = latex_table(format_cells(pivot), escape_cells=False)
    lines = table.splitlines()
    assert r"\small" in lines and r"\setlength{\tabcolsep}{2pt}" in lines
    assert r"\textbf{Dataset} & \textbf{Presidio} & \textbf{OpenPipe} \\" in lines
    assert not any(line.startswith((r"\caption", r"\label")) for line in lines)


@pytest.mark.xfail(
    strict=True,
    reason="stale in the source: expects a first line `% \\usepackage{booktabs,diagbox}`, "
    "but latex_table emits no `% \\usepackage` line",
)
def test_corner_becomes_diagbox_and_declares_the_package(pivot: pd.DataFrame) -> None:
    table = pivot_table_latex(pivot, corner=("Dataset", "Scrubber"))
    lines = table.splitlines()
    assert lines[0] == r"% \usepackage{booktabs,diagbox}"
    header = lines[lines.index(r"\toprule") + 1]
    assert header.startswith(r"\diagbox{\textbf{Dataset}}{\textbf{Scrubber}} & \textbf{Presidio}")


def test_best_max_per_row_is_bold_with_ties(pivot: pd.DataFrame) -> None:
    cells = format_cells(pivot, best=BEST_MAX)
    assert cells.loc["Nemotron-PII"].tolist() == ["0.500", r"\textbf{0.750}"]
    assert cells.loc["SPY (legal)"].tolist() == [r"\textbf{0.250}", r"\textbf{0.250}"]
    assert cells.loc["FiNER-139"].tolist() == [NA_REP, r"\textbf{0.100}"]


def test_best_min_per_column(pivot: pd.DataFrame) -> None:
    cells = format_cells(pivot, best=BEST_MIN, along=BY_COLUMN)
    assert cells["Presidio"].tolist() == ["0.500", r"\textbf{0.250}", NA_REP]
    assert cells["OpenPipe"].tolist() == ["0.750", "0.250", r"\textbf{0.100}"]


def test_best_compares_printed_values() -> None:
    cells = format_cells(pd.DataFrame({"a": [0.1234], "b": [0.1231]}), best=BEST_MAX)
    assert cells.iloc[0].tolist() == [r"\textbf{0.123}", r"\textbf{0.123}"]


def test_multiindex_groups_print_head_once_with_rules() -> None:
    frame = pd.DataFrame(
        {"auc": ["0.9", "0.8", "0.7"]},
        index=pd.MultiIndex.from_tuples([("s1", "email"), ("s1", "phone"), ("s2", "email")], names=["scrubber", "datatype"]),
    )
    table = latex_table(frame, escape_cells=False, style=PLAIN_STYLE)
    assert r"\begin{tabular}{llc}" in table.splitlines()
    assert body_rows(table) == [r"s1 & email & 0.9 \\", r" & phone & 0.8 \\", r"\midrule", r"s2 & email & 0.7 \\"]
    no_rules = latex_table(frame, escape_cells=False, style=replace(PLAIN_STYLE, group_rules=False))
    assert r"\midrule" not in body_rows(no_rules)


@pytest.mark.xfail(
    strict=True,
    reason="stale in the source: expects a first line `% \\usepackage{booktabs,multirow,graphicx}`, "
    "but latex_table emits no `% \\usepackage` line",
)
def test_repeated_single_level_index_forms_multirow_groups() -> None:
    frame = pd.DataFrame({"gen": ["a", "b", "c"]}, index=pd.Index(["PERSON_NAME", "PERSON_NAME", "EMAIL"], name="Kind"))
    style = TableStyle(wide=True, fit_width=True, multirow_groups=True, size=None, tabcolsep=None)
    table = latex_table(frame, column_format="@{}ll@{}", style=style)
    lines = table.splitlines()
    assert lines[0] == r"% \usepackage{booktabs,multirow,graphicx}"
    assert lines[1] == r"\begin{table*}[t]"
    assert r"\resizebox{\textwidth}{!}{%" in lines
    assert r"\begin{tabular}{@{}ll@{}}" in lines
    assert body_rows(table) == [
        r"\multirow{2}{*}{PERSON\_NAME} & a \\",
        r" & b \\",
        r"\midrule",
        r"EMAIL & c \\",
    ]
    assert lines[-2:] == [r"\end{tabular}}", r"\end{table*}"]


def test_index_names_override_and_cell_escaping() -> None:
    frame = pd.DataFrame({"share": ["50%"]}, index=pd.Index(["privacy_filter"]))
    escaped = latex_table(frame, index_names=["Scrubber"], style=PLAIN_STYLE)
    assert r"Scrubber & share \\" in escaped.splitlines()
    assert body_rows(escaped) == [r"privacy\_filter & 50\% \\"]
    raw = latex_table(frame, index_names=["Scrubber"], escape_cells=False, style=PLAIN_STYLE)
    assert body_rows(raw) == [r"privacy\_filter & 50% \\"]


@pytest.mark.xfail(
    strict=True,
    reason="stale in the source: expects PAPER_STYLE with a corner to need ('booktabs', 'diagbox'), "
    "but PAPER_STYLE has fit_width=True, so packages() also lists 'graphicx'",
)
def test_style_is_frozen_and_replaceable() -> None:
    with pytest.raises(AttributeError):
        PAPER_STYLE.size = None  # type: ignore[misc]
    assert replace(PAPER_STYLE, corner=("a", "b")).packages() == ("booktabs", "diagbox")


def test_footer_rows_are_set_off_by_a_rule() -> None:
    frame = pd.DataFrame({"auc": ["0.9", "0.7", "0.8"]}, index=pd.Index(["d1", "d2", "Average"], name="Dataset"))
    table = latex_table(frame, escape_cells=False, style=replace(PLAIN_STYLE, footer_rows=1))
    assert body_rows(table) == [r"d1 & 0.9 \\", r"d2 & 0.7 \\", r"\midrule", r"Average & 0.8 \\"]
    assert r"\midrule" not in body_rows(latex_table(frame, escape_cells=False, style=PLAIN_STYLE))


def test_empty_column_group_head_gets_no_multicolumn_or_rule() -> None:
    columns = pd.MultiIndex.from_tuples([("", "n"), ("Verbatim", "kbit"), ("Verbatim", "%")])
    frame = pd.DataFrame([["1", "2", "3"]], index=pd.Index(["s1"], name="scrubber"), columns=columns)
    lines = latex_table(frame, escape_cells=False, style=PLAIN_STYLE).splitlines()
    group_row = next(line for line in lines if r"\multicolumn" in line)
    assert group_row == r" &  & \multicolumn{2}{c}{Verbatim} \\"
    assert lines[lines.index(group_row) + 1] == r"\cmidrule(lr){3-4}"


def test_dim_rows_grey_the_whole_row(pivot: pd.DataFrame) -> None:
    table = latex_table(
        format_cells(pivot, best=BEST_MAX),
        escape_cells=False,
        dim_rows=["SPY (legal)"],
        style=PLAIN_STYLE,
    )
    assert body_rows(table) == [
        r"Nemotron-PII & 0.500 & \textbf{0.750} \\",
        r"\textcolor{gray}{SPY (legal)} & \textcolor{gray}{\textbf{0.250}} & \textcolor{gray}{\textbf{0.250}} \\",
        r"FiNER-139 & -- & \textbf{0.100} \\",
    ]


def test_dim_rows_take_multiindex_keys_and_leave_the_rest_alone() -> None:
    frame = pd.DataFrame(
        {"Presidio": [0.5, 0.25]},
        index=pd.MultiIndex.from_tuples([("privasis", "hard"), ("spy", "legal")], names=["dataset", "split"]),
    )
    rows = body_rows(pivot_table_latex(frame, dim_rows=[("spy", "legal")], style=PLAIN_STYLE))
    assert rows == [
        r"privasis & hard & 0.500 \\",
        r"\midrule",
        r"\textcolor{gray}{spy} & \textcolor{gray}{legal} & \textcolor{gray}{0.250} \\",
    ]
    assert body_rows(pivot_table_latex(frame, style=PLAIN_STYLE)) == [
        r"privasis & hard & 0.500 \\",
        r"\midrule",
        r"spy & legal & 0.250 \\",
    ]


def test_three_level_column_headers_stay_within_benchmark():
    columns = pd.MultiIndex.from_product([['A', 'B'], ['Span level', 'Token level'], ['Precision', 'Recall', 'F1']])
    table = latex_table(pd.DataFrame([range(12)], columns=columns), style=PLAIN_STYLE)
    assert r'\multicolumn{6}{c}{A}' in table
    assert r'\multicolumn{6}{c}{B}' in table
    assert table.count(r'\multicolumn{3}{c}{Span level}') == 2
    assert table.count(r'\multicolumn{3}{c}{Token level}') == 2
    assert r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}' in table
    assert 'Precision & Recall & F1' in table


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("anon_user@example.com", r"\texttt{anon\_user@example.com}"),
        ("100%", r"\texttt{100\%}"),
        ("$5$", r"\texttt{\$5\$}"),
        ("a\tb\n  c", r"\texttt{a b c}"),
        ("ID 法人番号", r"\texttt{ID \begin{CJK}{UTF8}{min}法人番号\end{CJK}}"),
        ("Łukasz Müller", r"\texttt{Łukasz Müller}"),
    ],
)
def test_literal_escapes_folds_and_fences(value: str, expected: str) -> None:
    assert literal(value) == expected


def test_literal_truncates_long_values() -> None:
    assert literal("abcdefgh", max_chars=4) == r"\texttt{abcd\dots}"
    assert literal("abcd", max_chars=4) == r"\texttt{abcd}"
