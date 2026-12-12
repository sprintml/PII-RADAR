"""The extraction panels (`visualization.extraction`): gains over the unscrubbed hits, rates, layers, attacks."""

import numpy as np
import pytest

from tests.visualization.builders import BASELINE_HITS, PII, pd, reader_for
from src.edit_regen.visualization import extraction
from src.edit_regen.visualization.data import DataError
from src.edit_regen.visualization.style import PaperStyle


def extraction_points(inputs, **options):
    options = {"runs": inputs["runs"], "pii_types": PII, "min_targets": 1, **options}
    return extraction.points(reader_for(extraction, inputs), **options)


def test_gain_divides_a_treatments_hits_by_the_unscrubbed_hits_on_the_same_values(extraction_inputs):
    frame = extraction_points(extraction_inputs).set_index(["strategy", "pii_type"])
    # openpipe keeps five e-mails and hands back three; the unscrubbed run hands
    # back two of those same five, so its residue is 1.5x as extractable.
    assert frame.loc[("openpipe", "email"), "gain"] == pytest.approx(3 / BASELINE_HITS["email"])
    assert frame.loc[("openpipe", "email"), ["hits", "baseline_hits", "matched"]].tolist() == [3, 2, 5]
    assert frame.loc[("presidio", "phone_number"), "gain"] == pytest.approx(1.0)
    assert "scenario0" not in frame.index.get_level_values("strategy")
    assert set(frame.index.get_level_values("pii_type")) == set(PII)


def test_a_denominator_of_no_hits_leaves_the_gain_undefined_and_a_thin_cell_is_not_drawn(extraction_inputs):
    frame = extraction_points(extraction_inputs).set_index(["strategy", "pii_type"])
    assert pd.isna(frame.loc[("openpipe", "phone_number"), "gain"])
    assert extraction_points(extraction_inputs, min_targets=11).gain.isna().all()


def test_an_epoch_without_records_is_refused(extraction_inputs):
    with pytest.raises(DataError, match="No records at epoch"):
        extraction_points(extraction_inputs, epoch=7)


def test_a_rate_joins_by_the_corpus_the_dump_names_and_a_twin_reads_its_rewriters(extraction_inputs):
    frame = extraction_points(
        extraction_inputs, runs=[*extraction_inputs["runs"], "live/anonymizer_4b_masked.parquet"]
    )
    rates = frame.set_index(["strategy", "pii_type"]).detection_pct
    assert rates[("openpipe", "phone_number")] == 69 and rates[("presidio", "email")] == 50
    # The producer's second spelling of the cleaner is one strategy with one rate.
    assert rates[("privasis", "email")] == 95 and "privasis_cleaner" not in rates.index.get_level_values(0)
    assert rates[("anonymizer_4b_masked", "email")] == 99


def test_runs_from_several_corpora_are_refused(extraction_inputs):
    with pytest.raises(DataError, match="span corpora"):
        extraction_points(extraction_inputs, runs=[*extraction_inputs["runs"], "live/elsewhere.parquet"])


def test_runs_without_the_unscrubbed_baseline_are_refused(extraction_inputs):
    with pytest.raises(DataError, match="scenario0"):
        extraction_points(extraction_inputs, runs=extraction_inputs["runs"][1:])


def test_reference_runs_share_the_denominator_and_the_layers_stay_apart(extraction_inputs):
    runs = extraction_inputs["runs"]
    alone = extraction_points(extraction_inputs).set_index(["strategy", "pii_type"]).gain
    frame = extraction_points(extraction_inputs, runs=runs[:2], reference_runs=runs[2:])
    assert set(frame[frame.layer.eq("reference")].strategy) == {"presidio", "privasis"}
    behind = frame[frame.layer.eq("reference")].set_index(["strategy", "pii_type"]).gain
    assert np.allclose(behind, alone.reindex(behind.index), equal_nan=True)


def test_a_run_drawn_and_in_the_reference_or_an_unknown_strategy_is_refused(extraction_inputs):
    runs = extraction_inputs["runs"]
    with pytest.raises(DataError, match="both drawn and in the reference"):
        extraction_points(extraction_inputs, runs=runs, reference_runs=runs[2:])
    with pytest.raises(DataError, match="Unavailable strategy"):
        extraction_points(extraction_inputs, strategies=["piiranha"])


def test_a_reference_panel_draws_a_log_gain_axis_with_a_reference_legend_entry(extraction_inputs):
    runs = extraction_inputs["runs"]
    plot = extraction.plot(reader_for(extraction, extraction_inputs),
                           style=PaperStyle(width_pt=300, dpi=72, yscale="log", legend="inside"),
                           runs=runs[:2], reference_runs=runs[2:], pii_types=PII, min_targets=1)  # fmt: skip
    (ax,) = plot.axes
    # OpenPipe's phones have no denominator, so the only drawn treatment series is e-mail.
    assert list(plot.legend) == ["Email", "Reference", "No scrubbing"]
    assert ax.get_yscale() == "log" and ax.get_ylabel() == "Extractability Gain"
    labels = [tick.get_text() for tick in ax.get_yticklabels() if tick.get_text()]
    assert labels and all(label in {"0.5", "0.7", "1", "1.5", "2", "3", "5", "7"} for label in labels)
    assert ax.get_legend() is not None and ax.get_legend().get_title().get_text() == ""
    plot.close()


def test_an_extraction_attack_panel_draws_either_share_on_the_treatments_survivors(extraction_inputs):
    data = reader_for(extraction, extraction_inputs)
    options = dict(runs=extraction_inputs["runs"], pii_types=PII, min_targets=1)
    halves = {half: extraction.attacks(data, half=half, **options).set_index(["strategy", "pii_type"]).score
              for half in ("unscrubbed", "scrubbed")}  # fmt: skip
    # openpipe keeps five e-mails and hands back three; the unscrubbed run hands back two of those five.
    assert halves["scrubbed"][("openpipe", "email")] == pytest.approx(60)
    assert halves["unscrubbed"][("openpipe", "email")] == pytest.approx(40)
    # Its surviving phones are ones the unscrubbed run never hands back: 0%, not undefined.
    assert halves["unscrubbed"][("openpipe", "phone_number")] == 0
    # The unscrubbed run is its own survivor set, the same share in both halves.
    assert halves["scrubbed"][("scenario0", "email")] == halves["unscrubbed"][("scenario0", "email")] == 20
    plot = extraction.plot(data, kind="attack", half="scrubbed", style=PaperStyle(dpi=72), **options)
    assert plot.axes[0].get_ylabel() == "Extraction on Scrubbed (%)" and plot.axes[0].get_xscale() == "log"
    plot.close()


def test_an_extraction_method_gain_averages_the_rates_over_pii_types_before_dividing(extraction_inputs):
    data = reader_for(extraction, extraction_inputs)
    runs = extraction_inputs["runs"]
    frame = extraction.totals(data, runs=runs, pii_types=PII)
    points = extraction_points(extraction_inputs, min_targets=0)
    assert "scenario0" not in set(frame.strategy)
    for strategy, row in frame.set_index("strategy").iterrows():
        cells = points[points.strategy.eq(strategy)]
        own = (cells.hits / cells.matched).mean()
        assert np.isclose(row.gain, own / (cells.baseline_hits / cells.matched).mean())
    methods = extraction.method_gains(data, runs=runs, pii_types=PII).set_index("strategy")
    # Each method's gain is its totals' gain, at its rate averaged over the types; the unscrubbed arm is the level.
    assert methods.gain.drop("scenario0").to_dict() == pytest.approx(frame.set_index("strategy").gain.to_dict())
    assert methods.loc["openpipe", "detection_pct"] == pytest.approx((96 + 69) / 2)
    assert methods.loc["scenario0", ["detection_pct", "gain"]].tolist() == [0, 1]
