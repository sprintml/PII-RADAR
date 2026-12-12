"""Rows of panels drawn by `visualization.combined`: one legend, shared axes, titles and attack halves."""

import pytest

from tests.visualization.builders import PII, use_recipes
from src.edit_regen.visualization import combined
from src.edit_regen.visualization.style import PaperStyle

ROW_WIDTH = PaperStyle(width_pt=700, dpi=72)


def test_a_combined_row_draws_both_families_under_one_legend(mia_inputs, extraction_inputs, monkeypatch):
    use_recipes(mia_inputs, monkeypatch)
    panels = ["mia_joint_random_detection_relation", "extraction_joint_gain_relation"]
    plot = combined.plot(
        combined.Reader(), style=PaperStyle(width_pt=700, dpi=72, label_size=12), panels=panels
    )
    assert len(plot.axes) == 2 and all(ax.get_legend() is None for ax in plot.axes)
    assert len(plot.figure.legends) == 1
    texts = [text.get_text() for text in plot.figure.legends[0].texts]
    assert texts == ["Email", "Phone Number", "Random Selection", "No scrubbing"]
    assert plot.figure.legends[0].texts[0].get_fontsize() == 12
    assert [ax.get_yscale() for ax in plot.axes] == ["linear", "log"]
    assert list(dict.fromkeys(plot.data.panel)) == panels
    plot.close()


def test_one_panel_is_drawn_as_it_stands_whatever_the_row_style(mia_inputs, monkeypatch):
    use_recipes(mia_inputs, monkeypatch)
    panel = "mia_joint_random_detection_relation"
    alone = combined.plot(combined.Reader(), style=ROW_WIDTH, panel=panel)
    # Its own size and its own legend.
    assert alone.figure.get_figwidth() == pytest.approx(300 / 72.27) and len(alone.figure.legends) == 1
    alone.close()


def test_a_combined_figure_needs_one_panel_or_a_row_of_known_panels(mia_inputs, monkeypatch):
    use_recipes(mia_inputs, monkeypatch)
    panel = "mia_joint_random_detection_relation"
    for wrong in ({}, {"panel": panel, "panels": [panel]}):
        with pytest.raises(ValueError, match="one panel or a row"):
            combined.plot(combined.Reader(), **wrong)
    with pytest.raises(ValueError, match="Unknown panels"):
        combined.plot(combined.Reader(), panel="mystery_plot")


def test_a_shared_log_axis_labels_the_levels_of_the_shared_span(extraction_inputs, monkeypatch):
    panels = ["extraction_joint_gain_relation", "extraction_openpipe_gain_relation"]
    use_recipes(extraction_inputs, monkeypatch,
                {"extraction_openpipe_gain_relation": {"runs": extraction_inputs["runs"][:2]}})  # fmt: skip
    own = [combined.plot(combined.Reader(), style=PaperStyle(width_pt=350, dpi=72), panels=[name])
           for name in panels]  # fmt: skip
    # The panels span different gains, so each alone labels other levels.
    assert list(own[0].axes[0].get_yticks()) != list(own[1].axes[0].get_yticks())
    for plot in own:
        plot.close()
    plot = combined.plot(combined.Reader(), style=ROW_WIDTH, panels=panels, sharey=True)
    first, second = plot.axes
    assert first.get_ylim() == second.get_ylim()
    assert list(first.get_yticks()) == list(second.get_yticks())
    assert all(low <= tick <= high for tick in first.get_yticks() for low, high in [first.get_ylim()])
    plot.close()


def test_attack_panels_of_both_halves_share_one_y_scale_and_a_shape_per_scrubber(mia_inputs, monkeypatch):
    options = dict(csv="live/scrub_raw.csv", strategies=["openpipe", "privasis"], pii_types=PII)
    use_recipes(mia_inputs, monkeypatch, {f"mia_{half}_fn_attack": {"kind": "attack", "half": half, **options}
                                          for half in ("unscrubbed", "scrubbed")})  # fmt: skip
    plot = combined.plot(combined.Reader(), style=ROW_WIDTH, sharey=True,
                         panels=["mia_unscrubbed_fn_attack", "mia_scrubbed_fn_attack"])  # fmt: skip
    assert plot.axes[0].get_ylim() == plot.axes[1].get_ylim()
    assert [ax.get_xlabel() for ax in plot.axes] == ["PII Detection Rate (%)"] * 2
    assert [ax.get_xscale() for ax in plot.axes] == ["log", "log"]
    assert [ax.get_ylabel() for ax in plot.axes] == ["MIA on Unscrubbed (%)", "MIA on Scrubbed (%)"]
    texts = [text.get_text() for text in plot.figure.legends[0].texts]
    assert texts == ["Email", "Phone Number", "OpenPipe Mask", "Privasis Cleaner", "No scrubbing (all PII)"]
    plot.close()


def test_a_row_of_method_gain_panels_keeps_its_titles_and_one_legend_with_bold_kinds(mia_inputs, monkeypatch):
    use_recipes(mia_inputs, monkeypatch, {"mia_methods_gain": {
        "kind": "method_gain", "highlight": "anonymizer_4b", "names": "highlight", "csv": "live/scrub_raw.csv",
        "pii_types": PII, "strategies": ["anonymizer_4b", "anonymizer_4b_masked", "privasis"]}})  # fmt: skip
    plot = combined.plot(combined.Reader(), style=PaperStyle(width_pt=700, dpi=72, legend="right"),
                         panels=["mia_methods_gain"] * 2, titles=["One", "Two"])  # fmt: skip
    assert [ax.get_title() for ax in plot.axes] == ["One", "Two"]
    assert all(ax.title.get_fontsize() == ax.xaxis.label.get_fontsize() for ax in plot.axes)
    (legend,) = plot.figure.legends
    # legend="right": one column beside the row, clear of the last panel, led by the first kind heading.
    plot.figure.canvas.draw()
    assert legend.get_window_extent().x0 >= plot.axes[-1].get_window_extent().x1
    assert legend.get_texts()[0].get_text() == "Masking"
    weights = {text.get_text(): text.get_fontweight() for text in legend.get_texts()}
    assert weights["Masking"] == weights["Rewriting"] == "bold" and weights["Privasis Cleaner"] == "normal"
    plot.close()
    with pytest.raises(ValueError, match="titles"):
        combined.plot(combined.Reader(), panels=["mia_methods_gain"], titles=["One", "Two"])
