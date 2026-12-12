"""The benchmark panels (`visualization.benchmark`): the cost frontier and the replacement shape."""

import pytest

from tests.visualization.builders import pd
from src.edit_regen.visualization import benchmark
from src.edit_regen.visualization.style import PaperStyle


def test_the_cost_frontier_shades_what_the_prior_methods_dominate(tmp_path):
    pd.DataFrame({
        "scrubber": ["presidio_t07", "piiranha", "anonymizer_4b", "privacy_filter", "regen_new_better"],
        "kchars_per_second": [100.0, 50.0, 5.0, 3.0, 30.0],
        "token_recall": [0.6, 0.75, 0.89, 0.87, 0.92],
    }).to_csv(tmp_path / "points.csv", index=False)  # fmt: skip
    plot = benchmark.plot(benchmark.Reader(tmp_path), kind="cost_frontier", csv="points.csv", metric="token_recall",
                          highlight="regen_new_better", ylabel="Token Recall",
                          style=PaperStyle(width_pt=340, dpi=72, font_size=8, legend="right"))  # fmt: skip
    (ax,) = plot.axes
    # The notebook's names are folded onto the methods'; privacy_filter is beaten on both axes by anonymizer_4b.
    assert set(plot.data.strategy) == {"presidio", "piiranha", "anonymizer_4b", "privacy_filter", "regen_new_better"}
    (staircase,) = [line for line in ax.lines if len(line.get_xdata()) > 2]
    left, bottom = ax.get_xlim()[0], ax.get_ylim()[0]
    assert list(staircase.get_xdata()) == pytest.approx([left, 5, 5, 50, 50, 100, 100])
    assert list(staircase.get_ydata()) == pytest.approx([0.89, 0.89, 0.75, 0.75, 0.6, 0.6, bottom])
    assert ax.get_xscale() == "log" and ax.get_ylabel() == "Token Recall"
    assert [text.get_text() for text in ax.texts] == ["PII-RADAR", "Prior-work frontier"]
    assert list(plot.legend) == ["Masking", "PIIRanha", "Presidio", "Privacy filter", " ", "  ", "Rewriting",
                                 "Anonymizer 4B"]  # fmt: skip
    plot.close()


def test_the_replacement_shape_puts_the_outcomes_beside_the_top_values_share(tmp_path):
    pd.DataFrame({"scrubber": ["openpipe_regen", "regen_new_better", "gold"], "placeholder": [0.38, 0.0, None],
                  "invalid": [0.09, 0.08, 0.06], "valid": [0.53, 0.92, 0.94]}).to_csv(tmp_path / "outcomes.csv",
                                                                                         index=False)  # fmt: skip
    pd.DataFrame([{"scrubber": s, "label": label, "n": n, "rank": 10, "cumulative": share}
                  for s, share in (("openpipe_regen", 0.0006), ("regen_new_better", 0.0007), ("gold", 0.0066))
                  for label, n in (("all", 100), ("email", 10))]).to_csv(tmp_path / "ranks.csv", index=False)  # fmt: skip
    plot = benchmark.plot(benchmark.Reader(tmp_path), kind="replacement_shape", outcomes="outcomes.csv",
                          ranks="ranks.csv", highlight="regen_new_better", style=PaperStyle(width_pt=480, dpi=72))  # fmt: skip
    left, right = plot.axes
    # The original values last, at the bottom; a missing outcome share is none.
    assert [text.get_text() for text in left.get_yticklabels()] == ["Ground Truth", "PII-RADAR", "OpenPipe"]
    weights = {text.get_text(): text.get_fontweight() for text in left.get_yticklabels()}
    assert weights["PII-RADAR"] == "bold" and weights["OpenPipe"] == "normal"
    frame = plot.data.set_index("scrubber")
    assert frame.loc["gold", "placeholder"] == 0 and frame.top_share.to_dict() == pytest.approx(
        {"gold": 0.66, "regen_new_better": 0.07, "openpipe_regen": 0.06})
    assert [text.get_text() for text in plot.figure.legends[0].texts] == ["Placeholder", "Invalid", "Valid"]
    assert right.get_xscale() == "log"
    plot.close()
