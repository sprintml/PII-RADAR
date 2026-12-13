"""The shared LaTeX table printer: markup structure, escaping, best-in-bold formatting and the style switches."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.detection_bench.common.latex import (
    BEST_MAX,
    LITERAL_MAX_CHARS,
    NA_REP,
    PAPER_STYLE,
    TableStyle,
    escape,
    format_cells,
    latex_table,
    literal,
)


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


def test_table_structure(pivot: pd.DataFrame) -> None:
    table = latex_table(format_cells(pivot), caption="cap", label="tab:x", escape_cells=False)
    lines = table.splitlines()
    assert lines[0] == r"\begin{table}[t]"
    assert r"\caption{cap}" in lines and r"\label{tab:x}" in lines
    assert r"\small" in lines and r"\setlength{\tabcolsep}{2pt}" in lines
    assert r"\begin{tabular}{lcc}" in lines
    assert lines[lines.index(r"\toprule") + 1] == r"\textbf{Dataset} & \textbf{Presidio} & \textbf{OpenPipe} \\"
    assert body_rows(table) == [
        r"Nemotron-PII & 0.500 & 0.750 \\",
        r"SPY (legal) & 0.250 & 0.250 \\",
        rf"FiNER-139 & {NA_REP} & 0.100 \\",
    ]
    # The tabular closes the `\resizebox` group too.
    assert lines[-2:] == [r"\end{tabular}}", r"\end{table}"]


def test_no_caption_or_label_without_them(pivot: pd.DataFrame) -> None:
    lines = latex_table(format_cells(pivot), escape_cells=False).splitlines()
    assert not any(line.startswith((r"\caption", r"\label")) for line in lines)


def test_corner_becomes_diagbox(pivot: pd.DataFrame) -> None:
    table = latex_table(format_cells(pivot), escape_cells=False, style=TableStyle(corner=("Dataset", "Scrubber")))
    lines = table.splitlines()
    header = lines[lines.index(r"\toprule") + 1]
    assert header.startswith(r"\diagbox{\textbf{Dataset}}{\textbf{Scrubber}} & \textbf{Presidio}")


def test_best_max_per_row_is_bold_with_ties(pivot: pd.DataFrame) -> None:
    cells = format_cells(pivot, best=BEST_MAX)
    assert cells.loc["Nemotron-PII"].tolist() == ["0.500", r"\textbf{0.750}"]
    assert cells.loc["SPY (legal)"].tolist() == [r"\textbf{0.250}", r"\textbf{0.250}"]
    assert cells.loc["FiNER-139"].tolist() == [NA_REP, r"\textbf{0.100}"]


def test_best_compares_printed_values() -> None:
    cells = format_cells(pd.DataFrame({"a": [0.1234], "b": [0.1231]}), best=BEST_MAX)
    assert cells.iloc[0].tolist() == [r"\textbf{0.123}", r"\textbf{0.123}"]


def test_multiindex_groups_print_head_once_with_rules() -> None:
    frame = pd.DataFrame(
        {"auc": ["0.9", "0.8", "0.7"]},
        index=pd.MultiIndex.from_tuples([("s1", "email"), ("s1", "phone"), ("s2", "email")], names=["scrubber", "datatype"]),
    )
    table = latex_table(frame, escape_cells=False)
    assert r"\begin{tabular}{llc}" in table.splitlines()
    assert body_rows(table) == [r"s1 & email & 0.9 \\", r" & phone & 0.8 \\", r"\midrule", r"s2 & email & 0.7 \\"]


def test_repeated_single_level_index_forms_multirow_groups() -> None:
    frame = pd.DataFrame({"gen": ["a", "b", "c"]}, index=pd.Index(["PERSON_NAME", "PERSON_NAME", "EMAIL"], name="Kind"))
    table = latex_table(frame, style=replace(PAPER_STYLE, wide=True, multirow_groups=True, value_align="l"))
    lines = table.splitlines()
    assert lines[0] == r"\begin{table*}[t]"
    assert r"\resizebox{\textwidth}{!}{%" in lines
    assert r"\begin{tabular}{ll}" in lines
    assert body_rows(table) == [
        r"\multirow{2}{*}{PERSON\_NAME} & a \\",
        r" & b \\",
        r"\midrule",
        r"EMAIL & c \\",
    ]
    assert lines[-2:] == [r"\end{tabular}}", r"\end{table*}"]


def test_index_names_override_and_cell_escaping() -> None:
    frame = pd.DataFrame({"share": ["50%"]}, index=pd.Index(["privacy_filter"]))
    escaped = latex_table(frame, index_names=["Scrubber"])
    assert r"\textbf{Scrubber} & \textbf{share} \\" in escaped.splitlines()
    assert body_rows(escaped) == [r"privacy\_filter & 50\% \\"]
    raw = latex_table(frame, index_names=["Scrubber"], escape_cells=False)
    assert body_rows(raw) == [r"privacy\_filter & 50% \\"]


def test_style_is_frozen() -> None:
    with pytest.raises(AttributeError):
        PAPER_STYLE.wide = True  # type: ignore[misc]


def test_empty_column_group_head_gets_no_multicolumn_or_rule() -> None:
    columns = pd.MultiIndex.from_tuples([("", "n"), ("Verbatim", "kbit"), ("Verbatim", "%")])
    frame = pd.DataFrame([["1", "2", "3"]], index=pd.Index(["s1"], name="scrubber"), columns=columns)
    lines = latex_table(frame, escape_cells=False).splitlines()
    group_row = next(line for line in lines if r"\multicolumn" in line)
    assert group_row == r" &  & \multicolumn{2}{c}{\textbf{Verbatim}} \\"
    assert lines[lines.index(group_row) + 1] == r"\cmidrule(lr){3-4}"


def test_three_level_column_headers_stay_within_benchmark():
    columns = pd.MultiIndex.from_product([['A', 'B'], ['Span level', 'Token level'], ['Precision', 'Recall', 'F1']])
    table = latex_table(pd.DataFrame([range(12)], columns=columns))
    assert r'\multicolumn{6}{c}{\textbf{A}}' in table
    assert r'\multicolumn{6}{c}{\textbf{B}}' in table
    assert table.count(r'\multicolumn{3}{c}{\textbf{Span level}}') == 2
    assert table.count(r'\multicolumn{3}{c}{\textbf{Token level}}') == 2
    assert r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}' in table
    assert r'\textbf{Precision} & \textbf{Recall} & \textbf{F1}' in table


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
    fits = "a" * LITERAL_MAX_CHARS
    assert literal(fits + "b") == rf"\texttt{{{fits}\dots}}"
    assert literal(fits) == rf"\texttt{{{fits}}}"
