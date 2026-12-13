"""The ablation views of the masking-coverage sweep: families, parameters, labels, loss weights, tables and the
per-parameter bar figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

from src.detection_bench.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK
from src.detection_bench.benchmarks.radar_ablations import (
    ABLATIONS,
    ARCHITECTURE,
    ATTENTION,
    BACKBONE,
    BASELINE,
    COPY_EQUALS_EDIT_SERIES,
    COPY_FIXED_SERIES,
    EDIT_WEIGHT,
    EQUAL_WEIGHTS,
    FRAMES,
    LOSS_WEIGHTS,
    OBJECTIVE,
    PARAMETER_DESCRIPTIONS,
    PARAMETER_SLUGS,
    PARAMETERS,
    RADAR,
    RADAR_LINES,
    RADAR_LOSS_WEIGHTS,
    RADAR_SETTING_BY_PARAMETER,
    REFERENCE,
    REFERENCE_STYLES,
    REFERENCE_SYSTEMS,
    SETTING_COLORS,
    ablation,
    benchmark_table,
    detection_figure,
    detection_overview_figure,
    display_name,
    loss_weight_frame,
    loss_weights,
    ordered,
    parameter_groups,
    parameter_label,
    rename_latex,
    summary_table,
    system_order,
    tradeoff_figure,
)
from src.detection_bench.benchmarks.selection import uses_copy_gate
from src.detection_bench.common.plot_utils import BASELINE_COLOR, COLOR_BY_SCRUBBER, COLORS_LIST, FANCY_NAMES
from src.detection_bench.common.scrubber_names import RADAR_ABLATION_TAGS

ABLATION_SYSTEMS = (
    "radar_abl_loss_copy1_edit1",
    "radar_abl_causal",
    "radar_abl_loss_copy0p1_edit0p1",
    "radar_abl_frames3",
    "radar_abl_loss_copy0p1_edit5",
)
REFERENCES = ("pii_radar", "radar_ckpts_8591", "radar_ckpts_7810", "radar_ckpts_7029")
SYSTEMS = (*ABLATION_SYSTEMS, *REFERENCES)
THRESHOLDS = (0.5, 0.9)
BENCHMARK_HEADS = {POOLED_BENCHMARK: "Micro avg", "nemotron_test": "Nemotron", "spy_legal": "SPY legal"}


def _sweep() -> pd.DataFrame:
    """A small stacked sweep: precision falls and recall rises with the threshold, both shifted per system."""
    rows = []
    for rank, system in enumerate(SYSTEMS):
        for index, threshold in enumerate(THRESHOLDS):
            for benchmark, head in BENCHMARK_HEADS.items():
                for level in ("token", "span"):
                    precision = 0.95 - 0.10 * index - 0.01 * rank
                    recall = 0.80 + 0.05 * index + 0.01 * rank
                    rows.append(
                        {
                            "scrubber": system, "benchmark": benchmark, "head": head, "copy_threshold": threshold,
                            "level": level, "precision": precision, "recall": recall,
                            "f1": 2 * precision * recall / (precision + recall),
                        }
                    )
    return pd.DataFrame(rows)


def _score(system: str, index: int) -> tuple[float, float]:
    rank = SYSTEMS.index(system)
    return 0.95 - 0.10 * index - 0.01 * rank, 0.80 + 0.05 * index + 0.01 * rank


def _bars(axis: plt.Axes) -> list[Rectangle]:
    """The bars of a panel: its rectangles in front of the band, which is a rectangle behind them."""
    return [patch for patch in axis.patches if isinstance(patch, Rectangle) and patch.get_zorder() == 2]


def _band(axis: plt.Axes) -> list[Rectangle]:
    return [patch for patch in axis.patches if isinstance(patch, Rectangle) and patch.get_zorder() == 0]


def _horizontal_lines(axis: plt.Axes) -> list:
    """The reference lines of a bar panel: each runs across the whole panel."""
    return [line for line in axis.lines if list(line.get_xdata()) == [0, 1]]


def _vertical_lines(axis: plt.Axes) -> list:
    """The reference lines of an overview panel: each runs down the whole panel."""
    return [line for line in axis.lines if list(line.get_ydata()) == [0, 1]]


def _legend_texts(figure: plt.Figure) -> list[str]:
    return [text.get_text() for text in figure.legends[0].get_texts()]


def test_every_registered_ablation_has_a_family_and_a_unique_label():
    assert [entry.tag for entry in ABLATIONS] == list(RADAR_ABLATION_TAGS)
    families = [entry.family for entry in ABLATIONS]
    assert families.count(ARCHITECTURE) == 3 and families.count(OBJECTIVE) == 5 and families.count(LOSS_WEIGHTS) == 9
    labels = [entry.label for entry in ABLATIONS]
    assert len(set(labels)) == len(labels)
    assert all(uses_copy_gate(tag) for tag in RADAR_ABLATION_TAGS), "the gate sweep only reads copy-gated tags"


def test_loss_weights_are_read_off_the_variant():
    assert loss_weights("loss_copy0p1_edit0p5") == (0.1, 0.5)
    assert loss_weights("loss_copy10_edit10") == (10.0, 10.0)
    assert loss_weights("causal") is None and loss_weights("loss_copy1") is None
    grid = {(entry.copy_weight, entry.edit_weight) for entry in ABLATIONS if entry.family == LOSS_WEIGHTS}
    assert grid == {
        (0.1, 0.1), (0.1, 0.5), (0.1, 5.0), (0.1, 10.0), (0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (5.0, 5.0), (10.0, 10.0)
    }
    assert RADAR_LOSS_WEIGHTS not in grid, "PII-RADAR's own weights were never ablated"
    assert ablation("radar_abl_loss_copy0p1_edit5").label == "Copy 0.1 / edit 5"


def test_parameter_groups_follow_the_recipe_parameters_in_order_of_setting():
    assert set(RADAR_SETTING_BY_PARAMETER) == set(PARAMETER_SLUGS) == set(PARAMETER_DESCRIPTIONS) == set(PARAMETERS)
    assert len(set(PARAMETER_SLUGS.values())) == len(PARAMETERS)
    assert all(entry.parameters and set(entry.parameters) <= set(PARAMETERS) for entry in ABLATIONS)
    groups = parameter_groups(RADAR_ABLATION_TAGS)
    assert list(groups) == list(PARAMETERS), "every parameter is ablated, the sections in PARAMETERS order"
    assert groups[FRAMES] == ["radar_abl_frames3", "radar_abl_frames5", "radar_abl_frames30", "radar_abl_frames100"]
    # Copy 0.1 / edit 0.1 lies on both loss series; each series ascends with its weights.
    assert groups[EDIT_WEIGHT] == [
        "radar_abl_loss_copy0p1_edit0p1", "radar_abl_loss_copy0p1_edit0p5", "radar_abl_loss_copy0p1_edit5",
        "radar_abl_loss_copy0p1_edit10",
    ]
    assert [ablation(tag).copy_weight for tag in groups[EQUAL_WEIGHTS]] == [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    assert all(ablation(tag).edit_weight == ablation(tag).copy_weight for tag in groups[EQUAL_WEIGHTS])
    # Absent parameters are left out and references ignored.
    assert parameter_groups(SYSTEMS) == {
        ATTENTION: ["radar_abl_causal"],
        FRAMES: ["radar_abl_frames3"],
        EDIT_WEIGHT: ["radar_abl_loss_copy0p1_edit0p1", "radar_abl_loss_copy0p1_edit5"],
        EQUAL_WEIGHTS: ["radar_abl_loss_copy0p1_edit0p1", "radar_abl_loss_copy1_edit1"],
    }
    assert parameter_groups(REFERENCES) == {}


def test_settings_name_each_ablation_inside_its_parameter():
    assert ablation("radar_abl_causal").setting(ATTENTION) == "causal"
    assert ablation("radar_abl_qwen3_4b").setting(BACKBONE) == "Qwen3-4B"
    assert ablation("radar_abl_frames3").setting(FRAMES) == "3"
    both = ablation("radar_abl_loss_copy0p1_edit0p1")
    assert both.setting(EDIT_WEIGHT) == both.setting(EQUAL_WEIGHTS) == "0.1"
    assert ablation("radar_abl_loss_copy0p1_edit5").setting(EDIT_WEIGHT) == "5"
    assert ablation("radar_abl_loss_copy2_edit2").setting(EQUAL_WEIGHTS) == "2"
    assert all(entry.setting(parameter) for entry in ABLATIONS for parameter in entry.parameters)
    for parameter, members in parameter_groups(RADAR_ABLATION_TAGS).items():
        settings = [ablation(tag).setting(parameter) for tag in members]
        assert len(set(settings)) == len(settings), parameter
    with pytest.raises(ValueError, match="does not change"):
        ablation("radar_abl_causal").setting(FRAMES)
    assert parameter_label("radar_abl_loss_copy0p1_edit0p1") == f"{EDIT_WEIGHT} / {EQUAL_WEIGHTS}"
    assert parameter_label("radar_abl_causal") == ATTENTION and parameter_label(RADAR) == REFERENCE


def test_unknown_systems_are_refused_or_read_as_references():
    with pytest.raises(ValueError, match="has no family"):
        ablation("radar_abl_new_idea")
    with pytest.raises(ValueError, match="neither loss series"):
        ablation("radar_abl_loss_copy0p5_edit2")
    with pytest.raises(ValueError, match="no `radar_abl_<variant>` tag"):
        ablation(RADAR)
    assert parameter_label(BASELINE) == REFERENCE
    assert display_name("radar_abl_qwen3_4b") == "Qwen3-4B backbone"
    assert display_name("somebody_else") == "somebody_else"


def test_references_are_named_pii_radar():
    assert display_name(BASELINE) == "PII-RADAR (step 7810)"
    assert display_name("radar_ckpts_7029") == "PII-RADAR (step 7029)"
    assert display_name(RADAR) == FANCY_NAMES[RADAR] == "PII-RADAR (ours)"
    assert not any("ecipe" in display_name(system) for system in REFERENCE_SYSTEMS)


def test_figures_take_the_house_colours():
    assert set(SETTING_COLORS) <= set(COLORS_LIST)
    assert len(SETTING_COLORS) >= max(len(members) for members in parameter_groups(RADAR_ABLATION_TAGS).values())
    assert COLOR_BY_SCRUBBER[RADAR] not in SETTING_COLORS and BASELINE_COLOR not in SETTING_COLORS
    assert REFERENCE_STYLES[BASELINE]["color"] == REFERENCE_STYLES[RADAR]["color"] == COLOR_BY_SCRUBBER[RADAR]


def test_system_order_groups_the_families_then_the_references():
    assert system_order([*SYSTEMS, "zz_other"]) == [
        "radar_abl_causal",
        "radar_abl_frames3",
        "radar_abl_loss_copy0p1_edit0p1",
        "radar_abl_loss_copy0p1_edit5",
        "radar_abl_loss_copy1_edit1",
        "radar_ckpts_7810",
        "radar_ckpts_7029",
        "radar_ckpts_8591",
        "pii_radar",
        "zz_other",
    ]
    frame = ordered(pd.DataFrame({"scrubber": ["pii_radar", "radar_abl_frames3"], "value": [1, 2]}))
    assert frame.scrubber.tolist() == ["radar_abl_frames3", "pii_radar"]
    assert frame.parameter.tolist() == [FRAMES, REFERENCE]
    assert frame.system.tolist() == ["3 frames per token", "PII-RADAR (ours)"]


def test_summary_table_reads_the_threshold_and_the_difference_to_the_baseline():
    table = summary_table(_sweep(), 0.9)
    assert table.index[0] == "radar_abl_causal" and table.index[-1] == "pii_radar"
    assert table.loc["radar_abl_causal", ("", "Parameter")] == ATTENTION
    assert table.loc[BASELINE, ("", "System")] == "PII-RADAR (step 7810)"
    precision, recall = _score("radar_abl_causal", 1)
    baseline_precision, baseline_recall = _score(BASELINE, 1)
    assert table.loc["radar_abl_causal", ("Span", "Precision")] == pytest.approx(precision)
    assert table.loc["radar_abl_causal", ("Token", "Δ Recall (pp)")] == pytest.approx(100 * (recall - baseline_recall))
    assert table.loc["radar_abl_causal", ("Span", "Δ Precision (pp)")] == pytest.approx(
        100 * (precision - baseline_precision)
    )
    assert table.loc[BASELINE, ("Span", "Δ F1 (pp)")] == 0
    with pytest.raises(ValueError, match="baseline"):
        summary_table(_sweep(), 0.9, baseline="radar_ckpts_1")


def test_benchmark_table_puts_the_complete_gold_average_last():
    table = benchmark_table(_sweep(), 0.5, metric="recall", level="token")
    assert table.columns.tolist() == ["Nemotron", "SPY legal", "Micro avg"]
    assert table.index[0] == "Causal attention"
    assert table.loc["Causal attention", "Nemotron"] == pytest.approx(_score("radar_abl_causal", 0)[1])


def test_loss_weight_frame_puts_copy_0p1_edit_0p1_on_both_series():
    frame = loss_weight_frame(_sweep(), 0.9)
    span = frame[frame.level.eq("span")]
    fixed = span[span.series.eq(COPY_FIXED_SERIES)]
    equal = span[span.series.eq(COPY_EQUALS_EDIT_SERIES)]
    assert fixed.edit_weight.tolist() == [0.1, 5.0]
    assert equal.edit_weight.tolist() == [0.1, 1.0]
    assert set(frame.scrubber) == {
        "radar_abl_loss_copy0p1_edit0p1", "radar_abl_loss_copy0p1_edit5", "radar_abl_loss_copy1_edit1"
    }


def test_rename_latex_swaps_escaped_tags_for_labels():
    table = r"radar\_abl\_causal & 0.9 \\ radar\_ckpts\_7810 & 0.8 \\ presidio\_t07 & 0.1"
    renamed = rename_latex(table, ["radar_abl_causal", BASELINE, "presidio_t07"])
    assert renamed == r"Causal attention & 0.9 \\ PII-RADAR (step 7810) & 0.8 \\ presidio\_t07 & 0.1"


def test_detection_figure_draws_a_bar_per_setting_against_the_pii_radar_lines():
    sweep = _sweep()
    figure = detection_figure(sweep, EDIT_WEIGHT, 0.9)
    axes = figure.axes
    assert len(axes) == 2 * 3, "token and span rows of precision, recall and F1"
    assert [axis.get_title() for axis in axes] == ["Precision", "Recall", "F1"] * 2
    for axis in axes:
        assert len(_bars(axis)) == 2, "one bar per setting"
        assert not any(bar.get_hatch() for bar in _bars(axis))
        assert [label.get_text() for label in axis.get_xticklabels()] == ["0.1", "5"]
        lines = _horizontal_lines(axis)
        assert len(lines) == len(RADAR_LINES)
        assert {line.get_color() for line in lines} == {COLOR_BY_SCRUBBER[RADAR]}
        assert _band(axis), "PII-RADAR's step range is shaded"
    # The legend holds PII-RADAR's two lines and its band, nothing else.
    assert _legend_texts(figure) == ["PII-RADAR (step 7810)", "PII-RADAR (ours)", "PII-RADAR, steps 7029–8591"]
    title = figure.get_suptitle()
    assert title.startswith(f"{EDIT_WEIGHT} (PII-RADAR: 2): copy threshold 0.9")
    assert "Not in the sweep: Copy 0.1 / edit 0.5, Copy 0.1 / edit 10" in title
    plt.close(figure)
    with pytest.raises(ValueError, match="No ablation of"):
        detection_figure(sweep, BACKBONE, 0.9)


def test_tradeoff_figure_draws_the_paths_of_one_parameter():
    figure = tradeoff_figure(_sweep(), EQUAL_WEIGHTS, marked_threshold=0.9)
    token_axis, span_axis = figure.axes
    # Two settings, PII-RADAR's two lines, and the band's two other checkpoints as thin grey paths.
    assert len(token_axis.lines) == len(span_axis.lines) == 2 + len(RADAR_LINES) + 2
    assert len(token_axis.collections[0].get_offsets()) == 2 + len(RADAR_LINES), "the 0.9 points are ringed"
    labels = _legend_texts(figure)
    assert labels[:4] == ["Copy 0.1 / edit 0.1", "Copy 1 / edit 1", "PII-RADAR (step 7810)", "PII-RADAR (ours)"]
    assert "PII-RADAR, steps 7029, 8591" in labels and "Copy threshold 0.9" in labels
    assert figure.get_suptitle().startswith(f"{EQUAL_WEIGHTS} (PII-RADAR: copy 0.1 / edit 2, not on this series)")
    plt.close(figure)


def test_tradeoff_figure_names_the_baseline_by_its_setting_among_the_settings():
    systems = ("radar_abl_frames3", "radar_abl_frames30", BASELINE)
    sweep = _sweep()
    sweep = pd.concat([sweep, sweep[sweep.scrubber.eq("radar_abl_frames3")].assign(scrubber="radar_abl_frames30")])
    figure = tradeoff_figure(
        sweep[sweep.scrubber.isin(systems)], FRAMES, references=(BASELINE,), band=(), with_title=False,
        setting_suffix="×",
    )
    assert _legend_texts(figure) == ["3×", "10×", "30×"]
    assert figure.legends[0].get_title().get_text() == FRAMES
    plt.close(figure)


def test_detection_overview_figure_puts_every_parameter_in_rows_of_horizontal_bars():
    sweep = _sweep()
    # Copy 0.1 / edit 0.1 sits in both loss groups, so it is a row of each.
    rows = [system for members in parameter_groups(sweep.scrubber).values() for system in members]
    assert len(rows) == len(ABLATION_SYSTEMS) + 1
    figure = detection_overview_figure(sweep, 0.9)
    axes = figure.axes
    assert len(axes) == 2 * 3, "token and span rows of precision, recall and F1"
    assert [axis.get_title() for axis in axes] == ["Precision", "Recall", "F1"] * 2
    for axis in axes:
        assert len(_bars(axis)) == len(rows)
        assert not any(bar.get_hatch() for bar in _bars(axis))
        assert len(_vertical_lines(axis)) == len(RADAR_LINES)
        assert _band(axis), "PII-RADAR's step range is shaded"
    labels = [label.get_text() for label in axes[0].get_yticklabels()]
    assert labels == [
        "Causal attention", "3 frames per token", "Copy 0.1 / edit 0.1", "Copy 0.1 / edit 5", "Copy 0.1 / edit 0.1",
        "Copy 1 / edit 1",
    ]
    # The labels stand once at the left of each row of panels, the first row on top; a row apart inside a parameter,
    # further between two.
    assert [bool(axis.get_yticklabels()) for axis in axes] == [True, False, False] * 2
    assert axes[0].yaxis_inverted()
    assert list(np.diff(axes[0].get_yticks()) > 1) == [True, True, False, True, False]
    # Colours restart with every parameter, so a bar keeps the colour of its parameter's section.
    colors = [to_hex(bar.get_facecolor()) for bar in _bars(axes[0])]
    first, second = SETTING_COLORS[0].lower(), SETTING_COLORS[1].lower()
    assert colors == [first, first, first, second, first, second]
    assert [axis.get_ylabel() for axis in axes[::3]] == ["Token level", "Span level"]
    # The legend holds PII-RADAR's two lines and its band, nothing else.
    assert _legend_texts(figure) == ["PII-RADAR (step 7810)", "PII-RADAR (ours)", "PII-RADAR, steps 7029–8591"]
    title = figure.get_suptitle()
    assert title.startswith("All ablations: copy threshold 0.9")
    assert "Not in the sweep:" in title
    plt.close(figure)
    with pytest.raises(ValueError, match="No ablation among"):
        detection_overview_figure(sweep[sweep.scrubber.isin(REFERENCES)], 0.9)
