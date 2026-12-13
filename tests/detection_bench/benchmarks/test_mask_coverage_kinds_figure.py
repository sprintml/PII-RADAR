"""The per-kind recall bars (`src.detection_bench.benchmarks.mask_coverage_kinds_figure`)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.detection_bench.benchmarks import mask_coverage_kinds as mk
from src.detection_bench.benchmarks import mask_coverage_kinds_figure as mkf
from src.detection_bench.common.plot_utils import FIGURE_SIZE_TWOCOL_IN

SYSTEMS = ("x", "y")
NAMES = {"x": "System X", "y": "System Y"}
COLORS = {"x": "#D81B60", "y": "#1833EC"}


def recall_table(rows):
    """A `mask_coverage_kinds.recall_table` from (label, gold, recall of x, recall of y) rows."""
    return pd.DataFrame(rows, columns=["label", mk.GOLD, *SYSTEMS]).set_index("label")


def tick_labels(axis):
    return [tick.get_text() for tick in axis.get_yticklabels()]


def headings(axis):
    return [text.get_text() for text in axis.texts]


@pytest.fixture
def figure():
    figure = mkf.recall_figure(
        recall_table(
            [
                ("PERSON_NAME", 266_299, 0.9, 0.8),
                ("DATE", 116_952, 0.1, None),
                ("GENERIC_ID", 103_256, 0.5, 0.7),
                ("EMAIL", 98_461, 1.0, 0.9),
                ("PHONE", 63_483, 0.95, 0.96),
                ("TIME", 48_428, 0.07, 0.06),
                ("OCCUPATION", 43_552, 0.01, 0.18),
                ("RELIGION", 910, 0.0, 0.2),
            ]
        ),
        SYSTEMS,
        names=NAMES,
        colors=COLORS,
        kind_names={"PERSON_NAME": "Name", "EMAIL": "E-mail"},
        title="Title",
    )
    yield figure
    plt.close(figure)


@pytest.mark.parametrize(
    "label,group",
    [
        ("PERSON_NAME", mkf.PROFILE_FIELDS),
        ("TAX_ID", mkf.PROFILE_FIELDS),
        ("IPV6", mkf.PROFILE_FIELDS),
        ("GENERIC_ID", mkf.OTHER_IDENTIFIERS),
        ("URL", mkf.OTHER_IDENTIFIERS),
        ("API_KEY", mkf.OTHER_IDENTIFIERS),
        ("DATE", mkf.OTHER_KINDS),
        ("OCCUPATION", mkf.OTHER_KINDS),
        ("SICKNESS_DAY_RECORDS", mkf.OTHER_KINDS),
    ],
)
def test_kind_group_puts_the_profile_schema_first(label, group):
    assert mkf.kind_group(label) == group


@pytest.mark.parametrize(
    "sizes,split",
    [((22, 14, 29), 2), ((22, 30, 5), 1), ((10, 1), 1), ((30,), 1), ((), 0)],
)
def test_column_split_keeps_the_taller_column_shortest(sizes, split):
    assert mkf.column_split(sizes) == split


@pytest.mark.parametrize(
    "gold,expected",
    [(266_299, "Name (266k)"), (1_000, "Name (1k)"), (910, "Name (910)")],
)
def test_row_label_counts_in_thousands_from_a_thousand_on(gold, expected):
    assert mkf.row_label("PERSON_NAME", gold, {"PERSON_NAME": "Name"}) == expected


def test_recall_figure_groups_the_kinds_into_two_columns(figure):
    left, right = figure.axes
    assert tick_labels(left) == [
        "Name (266k)",
        "E-mail (98k)",
        "Phone (63k)",
        "Generic ID (103k)",
    ]
    assert headings(left) == [mkf.PROFILE_FIELDS, mkf.OTHER_IDENTIFIERS]
    assert tick_labels(right) == [
        "Date (117k)",
        "Time (48k)",
        "Occupation (44k)",
        "Religion (910)",
    ]
    assert headings(right) == [mkf.OTHER_KINDS]
    assert left.get_ylim() == right.get_ylim()
    assert figure.get_figwidth() == pytest.approx(FIGURE_SIZE_TWOCOL_IN[0])


def test_recall_figure_draws_a_bar_per_system_and_valued_kind(figure):
    left, right = figure.axes
    assert len(left.patches) == 4 * len(SYSTEMS)
    # `y` has no recall for DATE, so the right panel holds one bar fewer; a recall of 0 is a bar of no width.
    widths = sorted(round(patch.get_width(), 3) for patch in right.patches)
    assert widths == [0.0, 0.01, 0.06, 0.07, 0.1, 0.18, 0.2]


def test_recall_figure_legend_follows_the_systems_and_carries_the_title(figure):
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        NAMES[system] for system in SYSTEMS
    ]
    assert legend.get_title().get_text() == "Title"


def test_recall_figure_refuses_an_empty_table():
    with pytest.raises(ValueError, match="empty"):
        mkf.recall_figure(recall_table([]), SYSTEMS, names=NAMES, colors=COLORS)
