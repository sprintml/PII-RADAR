"""The MIA panels (`visualization.mia`): model labels, reference pooling, gains, kinds and their drawing."""

import numpy as np
import pytest

from tests.visualization.builders import PII, mia_rows, pd, plt, reader_for
from src.edit_regen.visualization import mia, panels
from src.edit_regen.visualization.data import DataError
from src.edit_regen.visualization.style import REFERENCE_COLOR, PaperStyle

SCRUB_CSV = "live/scrub_raw.csv"


def mia_points(inputs, **options):
    return mia.points(reader_for(mia, inputs), pii_types=PII, **options)


@pytest.fixture
def scrub_gains(mia_inputs):
    """Per (strategy, PII type) points of the scrub run, with the masked rewriter drawn too."""
    frame = mia_points(mia_inputs, csv=SCRUB_CSV, strategies=[*mia_inputs["strategies"], "anonymizer_4b_masked"])
    return frame, frame.set_index(["strategy", "pii_type"])


@pytest.mark.parametrize("model,expected", [
    ("long_stories_scenario0", ("long_stories", "scenario0")),
    ("olmo_long_stories_privacy_filter", ("long_stories", "privacy_filter")),
    ("long_stories_random_openpipe", ("long_stories", "openpipe")),
    ("long_stories_rewritten_random_anonymizer_4b", ("long_stories", "anonymizer_4b")),
    ("long_stories_privasis_cleaner_masked", ("long_stories", "privasis_masked")),
    ("long_stories_gpt_privasis_cleaner_4b", ("long_stories_gpt", "privasis_cleaner_4b")),
    ("long_stories_qwen_scenario0", ("long_stories_qwen", "scenario0")),
    # Labels written before the rename keep the source's corpus name.
    ("nemotron_scenario0", ("long_stories", "scenario0")),
    ("nemotron_gpt_privasis_cleaner_4b", ("long_stories_gpt", "privasis_cleaner_4b")),
    ("mystery", ("", "mystery")),
])  # fmt: skip
def test_model_labels_name_the_corpus_and_the_scrubber(model, expected):
    assert mia.model_label(model) == expected


def test_references_pool_within_a_draw_and_a_missing_one_is_refused():
    raw = mia_rows(["long_stories_openpipe"]).sample(frac=1, random_state=17)
    raw = raw.assign(**{"TPR@5%FPR": raw.score, "baseline": 1.0})
    pooled = mia.pool_references(mia.normalize_results(raw, metric="TPR@5%FPR").assign(baseline=1.0))
    # Two PII types times three draws: the four references are one attack, not four.
    assert len(pooled) == 6 and "ref_idx" not in pooled
    assert (pooled.mia == 13 + pooled.bootstrap_idx).all()
    with pytest.raises(DataError, match="every reference for every draw"):
        mia.pool_references(mia.normalize_results(raw.iloc[1:], metric="TPR@5%FPR").assign(baseline=1.0))
    with pytest.raises(DataError, match="Duplicate"):
        mia.normalize_results(pd.concat([raw, raw.iloc[:1]]), metric="TPR@5%FPR")


def test_gain_is_the_mean_of_per_draw_ratios_at_the_recipes_metric(mia_inputs, scrub_gains):
    _, cells = scrub_gains
    cell = cells.loc[("openpipe", "phone_number")]
    # Each draw pools its references on both halves, then divides: the gain is
    # the mean of the per-draw ratios, never the ratio of the two means.
    assert np.isclose(cell.mia_pct, 14) and np.isclose(cell.baseline_pct, 7.5)
    assert np.isclose(cell.gain, np.mean([(13 + d) / (6.5 + d) for d in range(3)]))
    assert cell.draws == 3 and cell.gain_sd > 0
    auc = mia_points(mia_inputs, csv=SCRUB_CSV, strategies=["openpipe"], metric="AUC")
    assert np.isclose(auc.gain.iloc[0], np.mean([(14 + d) / (7.5 + d) for d in range(3)]))


def test_rates_join_by_corpus_and_name_and_a_masked_twin_reads_its_rewriters(scrub_gains):
    _, cells = scrub_gains
    # Floored at a 1% FNR; a masked twin reads its rewriter's rate and the
    # cleaner's second spelling its first.
    assert cells.loc[("openpipe", "phone_number"), "detection_pct"] == 69
    assert cells.loc[("anonymizer_4b", "email"), "detection_pct"] == 99
    assert cells.loc[("anonymizer_4b_masked", "email"), "detection_pct"] == 99
    assert cells.loc[("privasis", "email"), "detection_pct"] == 95


def test_a_missing_measurement_has_no_point_and_the_baseline_is_drawn_only_when_named(scrub_gains):
    frame, cells = scrub_gains
    assert ("openpipe", "email") not in cells.index and "scenario0" not in set(frame.strategy)
    assert set(frame.layer) == {"treatment"}


def test_an_unavailable_strategy_is_refused(mia_inputs):
    with pytest.raises(DataError, match="Unavailable strategy"):
        mia_points(mia_inputs, csv=SCRUB_CSV, strategies=["piiranha"])


def test_an_option_goes_to_the_function_that_takes_it_and_a_typo_is_refused(mia_inputs):
    data = reader_for(mia, mia_inputs)
    options = dict(csv=SCRUB_CSV, strategies=["anonymizer_4b", "privasis"], pii_types=PII)
    # A shared option only another kind takes is left out: a per-method panel has no error bars.
    plot = mia.plot(data, kind="method_score", highlight="anonymizer_4b", error_scale=1.96,
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    assert set(plot.data.strategy) == {"scenario0", "anonymizer_4b", "privasis"}
    plot.close()
    for typo in ({"error_scal": 1.96}, {"higlight": "privasis"}):
        with pytest.raises(ValueError, match="No kind takes"):
            mia.plot(data, **options, **typo)
    with pytest.raises(ValueError, match="kind must be one of"):
        mia.plot(data, kind="pie", **options)


def test_a_transfer_csv_is_found_by_either_spelling(mia_inputs):
    data = reader_for(mia, mia_inputs)
    assert data.transfer_csv("live/older_raw.csv", metric="AUC") == "live/older_scenario0_fn_raw.csv"
    assert data.transfer_csv(SCRUB_CSV, metric="AUC") == "live/scrub_long_stories_scenario0_fn_raw.csv"
    older = mia.points(data, csv="live/older_raw.csv", strategies=["openpipe"], pii_types=PII)
    assert older.detection_pct.tolist() == [96, 69] and older.corpus.eq("long_stories").all()


def test_a_reference_layer_is_drawn_behind_in_gray(mia_inputs):
    data = reader_for(mia, mia_inputs)
    options = dict(csv=SCRUB_CSV, reference_csv="live/random_raw.csv", pii_types=PII,
                   strategies=mia_inputs["strategies"])  # fmt: skip
    plot = mia.plot(
        data,
        style=PaperStyle(width_pt=300, dpi=72, labels={"reference": "Random Selection"}),
        **options,
    )
    (ax,) = plot.axes
    gray = [line for line in ax.lines if line.get_markeredgecolor() == REFERENCE_COLOR and len(line.get_xdata())]
    assert gray and all(line.get_zorder() == 1 and line.get_markerfacecolor() == "none" for line in gray)
    assert list(plot.legend) == ["Email", "Phone Number", "Random Selection", "No scrubbing"]
    assert set(plot.data.layer) == {"treatment", "reference"}
    # The random run's own gains stand behind the treatment's at the same rates.
    back = plot.data[plot.data.layer.eq("reference")].set_index(["strategy", "pii_type"])
    assert np.isclose(back.loc[("openpipe", "phone_number"), "mia_pct"], 16)
    front = plot.data[plot.data.layer.eq("treatment")].set_index(["strategy", "pii_type"])
    assert front.detection_pct.eq(back.detection_pct.reindex(front.index)).all()
    plot.close()


def test_the_panel_spans_the_drawn_rates_and_holds_the_legend_in_its_corner(mia_inputs):
    data = reader_for(mia, mia_inputs)
    style = PaperStyle(width_pt=300, dpi=72, legend="inside", label_size=12)
    plot = mia.plot(data, style=style, csv=SCRUB_CSV, strategies=mia_inputs["strategies"], pii_types=PII)
    (ax,) = plot.axes
    low, high = ax.get_xlim()
    # Not anchored at zero: the stretch below the weakest scrubber is empty.
    assert 0 < low < plot.data.detection_pct.min() and high > 99
    assert ax.get_ylim()[0] < 1.0 < ax.get_ylim()[1]
    legend = ax.get_legend()
    assert legend is not None and legend.get_title().get_text() == "PII Type:" and not plot.figure.legends
    assert ax.get_ylabel() == "MIA Leakage Gain" and ax.yaxis.label.get_fontsize() == 12
    assert ax.get_yscale() == "linear"
    plot.close()


def test_an_attack_panel_draws_either_half_of_the_gain_itself(mia_inputs):
    data = reader_for(mia, mia_inputs)
    options = dict(csv=SCRUB_CSV, strategies=["openpipe", "privasis"], pii_types=PII)
    halves = {half: mia.attacks(data, half=half, **options).set_index(["strategy", "pii_type"])
              for half in ("unscrubbed", "scrubbed")}  # fmt: skip
    # The unscrubbed half is the gain's denominator, the scrubbed half its numerator, both pooled per draw.
    assert np.isclose(halves["unscrubbed"].loc[("openpipe", "phone_number"), "score"], 7.5)
    assert np.isclose(halves["scrubbed"].loc[("openpipe", "phone_number"), "score"], 14)
    # The unscrubbed arm is always drawn, the same attack in both halves, at no detection.
    for frame in halves.values():
        base = frame.loc[("scenario0", "email")]
        assert np.isclose(base.score, 14) and base.detection_pct == 0


def test_an_attack_panel_refuses_an_unknown_half(mia_inputs):
    options = dict(csv=SCRUB_CSV, strategies=["openpipe", "privasis"], pii_types=PII)
    with pytest.raises(ValueError, match="half"):
        mia.attacks(reader_for(mia, mia_inputs), half="both", **options)


METHOD_GAIN_OPTIONS = dict(csv=SCRUB_CSV, pii_types=PII, strategies=["anonymizer_4b", "anonymizer_4b_masked", "privasis"])


def test_a_method_gain_panel_draws_each_methods_gain_over_every_pii_type(mia_inputs):
    data = reader_for(mia, mia_inputs)
    plot = mia.plot(data, kind="method_gain", highlight="anonymizer_4b", names="highlight",
                    arrow_from="anonymizer_4b_masked", style=PaperStyle(dpi=72, legend=False),
                    **METHOD_GAIN_OPTIONS)  # fmt: skip
    frame = plot.data.set_index("strategy")
    # A method's gain is that of totals; its rate the mean over the types it was attacked on.
    gains = mia.totals(data, **METHOD_GAIN_OPTIONS).set_index("strategy").gain
    assert frame.gain.drop("scenario0").to_dict() == pytest.approx(gains.to_dict())
    assert frame.loc["scenario0", ["detection_pct", "gain"]].tolist() == [0, 1]
    (ax,) = plot.axes
    assert ax.get_yscale() == "linear" and ax.get_ylabel() == "MIA Leakage Gain"
    assert ax.get_ylim() == pytest.approx((min(0.75, 0.95 * gains.min()), 1.08 * gains.max()))
    ratio = frame.gain["anonymizer_4b_masked"] / frame.gain["anonymizer_4b"]
    assert [text.get_text() for text in ax.texts] == [
        "Anonymizer 4B", "", f"{ratio:.1f}$\\times$ lower leakage", "No scrubbing"]
    assert list(plot.legend) == ["Masking", "anonymizer_4b_masked", " ", "  ", "Rewriting", "Privasis Cleaner"]
    plot.close()


def test_a_method_gain_panel_refuses_a_highlight_it_does_not_draw(mia_inputs):
    with pytest.raises(DataError, match="presidio"):
        mia.plot(reader_for(mia, mia_inputs), kind="method_gain", highlight="presidio",
                 style=PaperStyle(dpi=72), **METHOD_GAIN_OPTIONS)  # fmt: skip


def test_a_method_score_panel_draws_the_attack_on_the_missed_pii_against_the_unscrubbed_level(mia_inputs):
    data = reader_for(mia, mia_inputs)
    options = dict(csv=SCRUB_CSV, pii_types=PII, strategies=["anonymizer_4b", "openpipe", "privasis"])
    plot = mia.plot(data, kind="method_score", highlight="anonymizer_4b", names="highlight", ylabel="Missed (%)",
                    style=PaperStyle(dpi=72, label_size=12, legend="right"), **options)  # fmt: skip
    frame = plot.data.set_index("strategy")
    # Every scrubbed attack pools to 14%, the unscrubbed models' on all of their PII too: the level.
    assert frame.score.to_dict() == pytest.approx({"scenario0": 14, "anonymizer_4b": 14, "openpipe": 14, "privasis": 14})
    # openpipe was never attacked on e-mail, so its phones alone (69% detected) are its rate.
    assert frame.detection_pct.to_dict() == {"scenario0": 0, "anonymizer_4b": 99, "openpipe": 69, "privasis": 95}
    (ax,) = plot.axes
    assert ax.get_xlim() == (70, 100.5) and ax.get_ylim() == pytest.approx((11, 1.06 * 14))
    # The recipe's label, a touch smaller than the axis labels, along the figure's height.
    assert ax.get_ylabel() == "Missed (%)" and ax.yaxis.label.get_fontsize() == 10
    assert [text.get_text() for text in ax.texts] == ["Anonymizer 4B", "No scrubbing"]
    assert list(plot.legend) == ["Masking", "OpenPipe Mask", " ", "  ", "Rewriting", "Privasis Cleaner"]
    plot.close()


def test_an_agreement_panel_pairs_each_cell_of_two_runs_around_the_diagonal():
    # Four cells in both runs, ranked alike but not in proportion, and one in the first run only.
    x, y = [1.0, 1.5, 2.0, 2.5], [1.0, 1.2, 1.4, 3.0]
    cells = [("openpipe", "email"), ("openpipe", "phone_number"), ("privasis", "email"), ("privasis", "phone_number")]
    frame = pd.DataFrame(
        [dict(strategy=s, pii_type=pii, layer=layer, gain=gain, gain_sd=0.1)
         for layer, gains in (("treatment", x), ("reference", y)) for (s, pii), gain in zip(cells, gains)]
        + [dict(strategy="anonymizer_4b", pii_type="email", layer="treatment", gain=9.0, gain_sd=0.1)]
    )  # fmt: skip
    style = PaperStyle(dpi=72, legend="inside", labels={"treatment": "One", "reference": "Two"})
    with style.rc():
        fig, (ax,) = style.figure()
        entries = panels.agreement(ax, frame, style, ylabel="MIA Leakage Gain", error_scale=1.96)
    assert ax.get_xlim() == ax.get_ylim() and ax.get_xlim()[1] < 9
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("MIA Leakage Gain, One", "MIA Leakage Gain, Two")
    pearson = np.corrcoef(x, y)[0, 1]
    assert [text.get_text() for text in ax.texts] == [
        "$y = x$", f"Pearson $r$ = {pearson:.2f}\nSpearman $\\rho$ = 1.00"]
    assert f"{pearson:.2f}" != "1.00" and list(entries) == ["Email", "Phone Number"]
    plt.close(fig)


def test_an_agreement_panel_without_a_reference_run_is_refused(mia_inputs):
    # Its y is the reference run's.
    with pytest.raises(ValueError, match="reference_csv"):
        mia.plot(reader_for(mia, mia_inputs), kind="agreement", csv=SCRUB_CSV,
                 strategies=["anonymizer_4b"], pii_types=PII)  # fmt: skip
