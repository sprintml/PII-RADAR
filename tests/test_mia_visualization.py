"""RMIA comparison CSVs, leakage-gain calculations, live updates and paper exports."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from src.edit_regen.visualization.data import REPO, DataError
from src.edit_regen.visualization.mia import (
    PLOTS,
    REFERENCE_COLOR,
    table_mia_detection_relation,
)
from src.edit_regen.visualization.mia_data import (
    MIAData,
    load_config as load_mia_config,
    normalize_results,
    pool_references,
    scenario,
)
from src.edit_regen.visualization.__main__ import parser
from src.edit_regen.visualization.paper import PaperStyle, render_one, run


BASELINE_MODEL = "privasis_scenario0"
PII = ("email", "phone_number")
# The lending run: an unscrubbed arm, a tag scrubber and a rewriter.
SCRUB_MODELS = ["privasis_scenario0", "privasis_openpipe", "privasis_privasis",
                "privasis_rewritten_anonymizer_4b"]  # fmt: skip
# The borrowing run: the same scrubbers after random replacement, and no
# unscrubbed arm, because replacing every PII is not the absence of scrubbing.
RANDOM_MODELS = ["privasis_random_openpipe", "privasis_random_privasis_cleaner",
                 "privasis_rewritten_random_anonymizer_4b"]  # fmt: skip
TAG = ["scenario0", "openpipe", "privasis"]
REWRITE = ["scenario0", "privasis", "anonymizer_4b"]


def _csv_rows(models, *, explicit=True):
    rows = []
    for model in models:
        for pii in PII:
            for ref in range(4):
                for draw in range(3):
                    rows.append(dict(model=model, dataset=model, pii_type=pii,
                                     ref_idx=ref, bootstrap_idx=draw, score=10 + 2 * ref + draw))
    frame = pd.DataFrame(rows)
    return frame if explicit else frame.drop(columns="bootstrap_idx")


def _fn_rows(frame):
    """The baseline transfer CSV: the unscrubbed models on every other treatment's false negatives."""
    transfer = frame[frame.dataset != BASELINE_MODEL].copy()
    transfer["model"] = BASELINE_MODEL
    # Varies with the draw as well as the reference, so a mean of ratios is not a ratio of means.
    transfer["score"] = 5 + transfer.ref_idx + transfer.bootstrap_idx
    return transfer


def _widen(rows):
    """One score column per metric, as the producer writes; `score` repeats TPR@5%FPR."""
    return rows.assign(**{"AUC": rows.score + 1, "TPR@5%FPR": rows.score}).drop(columns="score")


def _write(directory, name, frame, *, wide=False, fn=True):
    """An RMIA CSV and, unless the run borrows one, its ``*_scenario0_fn_raw.csv`` sibling."""
    parts = [("", frame), ("_scenario0_fn", _fn_rows(frame))] if fn else [("", frame)]
    for part, rows in parts:
        (_widen(rows) if wide else rows).to_csv(directory / f"{name}{part}_raw.csv", index=False)
    return f"{name}_raw.csv"


@pytest.fixture
def mia_inputs(tmp_path):
    source = tmp_path / "processed"
    source.mkdir()
    root = tmp_path / "plot_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    scrub = _csv_rows(SCRUB_MODELS)
    scrub = scrub[~((scrub.model == "privasis_openpipe") & (scrub.pii_type == "email"))]
    random = _csv_rows(RANDOM_MODELS)
    for wide in (False, True):
        suffix = "_wide" if wide else ""
        _write(source, f"scrub{suffix}", scrub, wide=wide)
        _write(source, f"random{suffix}", random, wide=wide, fn=False)
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({
        "version": 1,
        # anonymizer_4b is recorded as perfect; the reader floors it to a 1% FNR.
        "rates": {pii: {"scenario0": 0.0, "openpipe": rate, "privasis": 0.95, "anonymizer_4b": 1.0}
                  for pii, rate in zip(PII, (0.96, 0.69))},
    }))
    config = tmp_path / "catalog.yaml"
    config.write_text(yaml.safe_dump(dict(version=1, repository_root=str(tmp_path),
        data_root=str(root), output_root=str(tmp_path / "out"), detection_rates=str(detection))))

    def scrubbers(suffix=""):
        return {"Scrubbers": f"live/scrub{suffix}_raw.csv"}

    def randoms(suffix=""):
        return {"Random replacement": {"csv": f"live/random{suffix}_raw.csv",
                                       "unscrubbed_from": f"live/scrub{suffix}_raw.csv"}}

    both = {**scrubbers(), **randoms()}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "version": 1,
        "shared": {"formats": ["png"], "pii_types": list(PII),
                   "style": {"width_pt": 480, "dpi": 72}},
        "visuals": {
            "mia_scrubber_detection_relation": {"csvs": scrubbers(), "strategies": TAG},
            "mia_rewrite_detection_relation": {
                "csvs": scrubbers(), "strategies": REWRITE, "panels": "pii_type"},
            "mia_random_detection_relation": {"csvs": randoms(), "strategies": TAG},
        },
    }))
    return dict(config=config, recipe=recipe, source=source, root=root, output=tmp_path / "out",
                scrubbers=scrubbers, randoms=randoms,
                tag={"csvs": both, "strategies": TAG, "pii_types": list(PII)},
                rewrite={"csvs": scrubbers(), "strategies": REWRITE, "pii_types": list(PII),
                         "panels": "pii_type"})


def test_default_mia_catalog_uses_shared_plot_data_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_mia_config()["data_root"] == REPO / "plot_data" / "mia"


@pytest.mark.parametrize("explicit", [False, True])
def test_reference_pooling_leaves_one_row_per_draw_and_aligns_explicit_ids(explicit):
    raw = _csv_rows(["privasis_openpipe"], explicit=explicit)
    if explicit:
        raw = raw.sample(frac=1, random_state=17)
    pooled = pool_references(normalize_results(raw, metric="TPR@5%FPR"))
    # Two PII types times three draws: the four references are one attack, not four.
    assert len(pooled) == 6 and "ref_idx" not in pooled
    for row in pooled.itertuples():
        assert row.mia == 13 + row.bootstrap_idx
    assert set(pooled.bootstrap_alignment) == {
        "bootstrap_idx" if explicit else "within-reference row order"
    }


def test_missing_reference_draw_and_duplicate_ids_are_rejected():
    raw = _csv_rows(["privasis_openpipe"])
    with pytest.raises(DataError, match="every reference for every draw"):
        pool_references(normalize_results(raw.iloc[1:], metric="AUC"))
    with pytest.raises(DataError, match="Duplicate"):
        normalize_results(pd.concat([raw, raw.iloc[:1]]), metric="AUC")


@pytest.mark.parametrize("model,expected", [
    ("privasis_scenario0", "scenario0"),
    ("olmo_privasis_privacy_filter", "privacy_filter"),
    ("privasis_random_openpipe", "openpipe"),
    ("privasis_rewritten_anonymizer_4b", "anonymizer_4b"),
    ("privasis_rewritten_random_regen_text", "regen_text"),
    # One cleaner under two producer spellings; privasis_short stores its
    # privasis_privasis pickles under olmo_privasis_privasis_cleaner.
    ("privasis_privasis", "privasis"),
    ("privasis_random_privasis_cleaner", "privasis"),
    ("some_other_producer", "some_other_producer"),
])
def test_treatment_prefixes_resolve_to_one_scrubber_name(model, expected):
    assert scenario(model) == expected


def test_score_units_and_declared_metric_are_validated():
    raw = _csv_rows(["privasis_openpipe"])
    with pytest.raises(DataError, match="does not contain metric"):
        normalize_results(raw.assign(metric="AUC"), metric="TPR@5%FPR")
    with pytest.raises(DataError, match="percent"):
        normalize_results(raw.assign(score=101), metric="AUC")


def test_the_recipe_selects_which_metric_the_gain_is_taken_at(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = {**mia_inputs["tag"], "csvs": mia_inputs["scrubbers"]("_wide")}
    default = table_mia_detection_relation(data, **options)
    auc = table_mia_detection_relation(data, **options, metric="AUC")
    assert default.parameters["metric"] == "TPR@5%FPR"
    # The wide CSV's AUC column is one point above its TPR@5%FPR column.
    assert np.allclose(auc.data.mia_pct.dropna(), default.data.mia_pct.dropna() + 1)
    assert set(auc.data.metric) == {"AUC"}
    with pytest.raises(ValueError, match="metric must be one of"):
        table_mia_detection_relation(data, **options, metric="TPR@10%FPR")


def test_detection_rates_are_floored_at_one_percent_fnr(mia_inputs):
    rates = MIAData(mia_inputs["config"]).detection().set_index(["strategy", "pii_type"])
    # Recorded as perfect detection; the corpus keeps 1% of every PII type.
    assert rates.loc[("anonymizer_4b", "email"), "detection_pct"] == 99
    assert rates.loc[("openpipe", "email"), "detection_pct"] == 96
    assert rates.loc[("scenario0", "email"), "detection_pct"] == 0


def test_shipped_detection_rates_cover_the_measured_strategies_only():
    rates = yaml.safe_load((REPO / "config/visualization/mia_detection.yaml").read_text())["rates"]
    assert not any("scrubadub" in values for values in rates.values())
    tag = {"openpipe", "piiranha", "presidio", "privacy_filter", "privasis"}
    assert tag <= set(rates["email"])
    # Every tag scrubber has a name rate; presidio's is the presidio_t07
    # measurement, recorded as 1 - its FNR of 0.07419.
    assert tag <= set(rates["name"])
    assert rates["name"]["presidio"] == pytest.approx(1 - 0.07419)


def test_privasis_is_one_strategy_across_both_runs(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_detection_relation(data, **mia_inputs["tag"])
    frame = table.data.set_index(["cohort", "strategy", "pii_type"])
    assert "privasis_cleaner" not in set(table.data.strategy)
    for cohort in ("Scrubbers", "Random replacement"):
        assert frame.loc[(cohort, "privasis", "email"), "detection_pct"] == 95
        assert frame.loc[(cohort, "privasis", "email"), "valid_draws"] == 3


def test_borrowed_unscrubbed_arm_supplies_the_point_and_the_denominator(mia_inputs):
    data = MIAData(mia_inputs["config"])
    frame = table_mia_detection_relation(data, **mia_inputs["tag"]).data
    frame = frame.set_index(["cohort", "strategy", "pii_type"])
    borrowed = frame.loc[("Random replacement", "scenario0", "email")]
    # The lending run's own unscrubbed point, verbatim, and its own denominator.
    assert borrowed.detection_pct == 0 and borrowed.gain == 1 and borrowed.valid_draws == 3
    assert borrowed.mia_pct == frame.loc[("Scrubbers", "scenario0", "email"), "mia_pct"]
    # A treatment the borrowing run shares with the lending one divides by the
    # lending run's transfer attack on the same strategy's false negatives.
    cell = frame.loc[("Random replacement", "openpipe", "phone_number")]
    assert np.isclose(cell.mia_pct, 14.0) and np.isclose(cell.baseline_pct, 7.5)
    assert np.isclose(cell.gain, np.mean([(13 + d) / (6.5 + d) for d in range(3)]))


def test_a_borrow_is_refused_when_it_would_hide_a_run_of_its_own(mia_inputs):
    data = MIAData(mia_inputs["config"])
    with pytest.raises(DataError, match="has its own scenario0"):
        data.gains("live/scrub_raw.csv", metric="AUC", unscrubbed_csv="live/random_raw.csv")
    with pytest.raises(DataError, match="carries no scenario0 self-attack rows to lend"):
        data.gains("live/random_raw.csv", metric="AUC", unscrubbed_csv="live/random_wide_raw.csv")
    with pytest.raises(ValueError, match="unscrubbed_from must name a different CSV"):
        table_mia_detection_relation(
            data, csvs={"Random": {"csv": "live/random_raw.csv",
                                   "unscrubbed_from": "live/random_raw.csv"}}
        )
    with pytest.raises(DataError, match="no self-attack rows|must be named"):
        data.gains("live/scrub_scenario0_fn_raw.csv", metric="AUC")


def test_detection_remains_known_when_a_measurement_is_missing(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_detection_relation(data, **mia_inputs["tag"])
    row = table.data.set_index(["cohort", "strategy", "pii_type"]).loc[
        ("Scrubbers", "openpipe", "email")
    ]
    assert np.isnan(row.gain)
    assert row.detection_pct == 96.0
    assert row.valid_draws == 0
    assert "N/A" in table.latex()


def test_one_cohort_is_one_panel_labelled_without_the_metric(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_scrubber_detection_relation"](
        data, csvs=mia_inputs["scrubbers"](), strategies=TAG, pii_types=list(PII)
    )
    try:
        assert plot.axes.shape == (1, 1)
        ax = plot.axes.flat[0]
        assert ax.get_title() == "Scrubbers"
        # The metric is introduced in the prose, not repeated on the axis.
        assert ax.get_ylabel() == "Leakage Gain"
        assert ax.get_xlabel() == "PII Detection Rate (%)"
        # The rate is plotted as measured, ascending to the right.
        assert ax.get_xscale() == "linear"
        low, high = ax.get_xlim()
        assert low < 0 < 100 < high
        points = np.asarray(ax.containers[0][0].get_xdata(), dtype=float)
        # Email: PrivASIS at 95, no scrubbing at 0; OpenPipe has no measurement.
        assert sorted(points) == [0.0, 95.0]
        labels = [text.get_text() for text in plot.figure.legends[0].get_texts()]
        # The dashed gain-1.0 line is named last, after the series it is read against.
        assert labels == ["PII Type:", "Email", "Phone Number", "No scrubbing"]
    finally:
        plot.close()


def test_a_log_gain_axis_labels_its_levels_and_holds_the_legend_inside(mia_inputs):
    data = MIAData(mia_inputs["config"])
    style = PaperStyle(width_pt=260, height_in=2.4, dpi=72, yscale="log", legend="inside")
    plot = PLOTS["mia_scrubber_detection_relation"](
        data, csvs=mia_inputs["scrubbers"](), strategies=TAG, pii_types=list(PII), style=style
    )
    try:
        ax = plot.axes.flat[0]
        assert ax.get_yscale() == "log"
        low, high = ax.get_ylim()
        # A ratio's frame never reaches 0, and gain 1.0 is the level every panel
        # draws, so it stays in view with room under it.
        assert 0 < low < 1.0 < high
        assert 1.0 in [tick for tick in ax.get_yticks() if low <= tick <= high]
        # Inside the frame the legend belongs to the panel, not the figure, and
        # the heading is its title rather than a first entry.
        assert not plot.figure.legends
        legend = ax.get_legend()
        assert legend.get_title().get_text() == "PII Type:"
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels == ["Email", "Phone Number", "No scrubbing"]
    finally:
        plot.close()


def test_panel_titles_go_and_axis_labels_take_their_own_size(mia_inputs):
    data = MIAData(mia_inputs["config"])
    style = PaperStyle(width_pt=260, dpi=72, font_size=9, label_size=11, panel_titles=False)
    plot = PLOTS["mia_scrubber_detection_relation"](
        data, csvs=mia_inputs["scrubbers"](), strategies=TAG, pii_types=list(PII), style=style
    )
    try:
        ax = plot.axes.flat[0]
        assert ax.get_title() == ""
        # Both labels take label_size; the ticks stay on the font_size hierarchy.
        assert ax.xaxis.label.get_fontsize() == 11 and ax.yaxis.label.get_fontsize() == 11
        assert ax.get_xticklabels()[0].get_fontsize() == 7
    finally:
        plot.close()


def test_the_axis_spans_the_selected_rates_rather_than_starting_at_zero(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_scrubber_detection_relation"](
        data, csvs=mia_inputs["scrubbers"](), strategies=["openpipe", "privasis"],
        pii_types=list(PII),
    )
    try:
        # Rates 69, 95 and 96. Withholding the unscrubbed 0 leaves the stretch
        # below the weakest scrubber empty, and the axis does not reserve it.
        low, high = plot.axes.flat[0].get_xlim()
        assert 60 < low < 69 and 96 < high < 105
    finally:
        plot.close()


def test_rewrite_panels_name_every_model_in_paper_order(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_rewrite_detection_relation"](data, **mia_inputs["rewrite"])
    try:
        # One cohort needs no row of its own: one panel per PII type, models named.
        assert plot.axes.shape == (1, 2)
        assert [ax.get_title() for ax in plot.axes.flat] == ["Email", "Phone Number"]
        assert [ax.get_ylabel() for ax in plot.axes.flat] == ["Leakage Gain"] * 2
        labels = [text.get_text() for text in plot.figure.legends[0].get_texts()]
        assert labels == ["No scrubbing", "PrivASIS", "Anonymizer 4B"]
    finally:
        plot.close()


def test_a_reference_cohort_is_drawn_behind_the_treatment_in_grey(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_random_detection_relation"](
        data, csvs=mia_inputs["randoms"](), reference=mia_inputs["scrubbers"](),
        strategies=["openpipe", "privasis"], pii_types=list(PII),
    )
    try:
        # The backdrop claims no panel of its own; the panel is still the treatment's.
        assert plot.axes.shape == (1, 1)
        ax = plot.axes.flat[0]
        assert ax.get_title() == "Random"
        marks = [line for line in ax.get_lines() if line.get_markeredgecolor() == REFERENCE_COLOR]
        assert marks and all(
            line.get_markerfacecolor() == "none" and line.get_zorder() < 2 for line in marks
        )
        treated = {x for container in ax.containers
                   for x in np.asarray(container[0].get_xdata(), dtype=float)}
        marked = [x for line in marks for x in np.asarray(line.get_xdata(), dtype=float)]
        # Replacement reuses its scrubber's rate, so every pair shares one
        # vertical: email/PrivASIS, phone/OpenPipe, phone/PrivASIS. OpenPipe's
        # email gain is missing from both layers, since the lending run's
        # transfer CSV never attacked it.
        assert sorted(marked) == [69.0, 95.0, 95.0] and set(marked) == treated
        labels = [text.get_text() for text in plot.figure.legends[0].get_texts()]
        # Both layers are named, so the PII-type heading over all of them goes,
        # and the reference line still comes last.
        assert labels == ["Email", "Phone Number", "Scrubbers", "No scrubbing"]
        assert set(plot.table.data.layer) == {"treatment", "reference"}
    finally:
        plot.close()


def test_a_reference_cohort_needs_a_label_of_its_own(mia_inputs):
    data = MIAData(mia_inputs["config"])
    with pytest.raises(ValueError, match="label of its own"):
        table_mia_detection_relation(
            data, csvs=mia_inputs["scrubbers"](), reference=mia_inputs["scrubbers"](),
            strategies=TAG, pii_types=list(PII),
        )


def test_several_cohorts_still_face_along_the_rows(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_rewrite_detection_relation"](data, **{**mia_inputs["rewrite"],
                                                            "csvs": mia_inputs["tag"]["csvs"]})
    try:
        assert plot.axes.shape == (2, 2)
        assert [ax.get_ylabel() for ax in plot.axes[:, 0]] == [
            "Scrubbers Leakage Gain", "Random Leakage Gain",
        ]
    finally:
        plot.close()


def test_live_symlink_updates_invalidate_only_selected_inputs(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = mia_inputs["tag"]
    before = table_mia_detection_relation(data, **options)
    stamp = data.watch_stamp()
    path = mia_inputs["source"] / "scrub_raw.csv"
    frame = pd.read_csv(path)
    frame["score"] += 5
    frame.to_csv(path, index=False)
    assert stamp != data.watch_stamp()
    after = table_mia_detection_relation(data, **options)
    treated = after.data.gain.notna() & after.data.cohort.eq("Scrubbers")
    # Only the lending run's own half moved; the untouched transfer CSV still divides it.
    assert np.allclose(after.data.mia_pct[treated], before.data.mia_pct[treated] + 5)
    moved = treated & after.data.strategy.ne("scenario0")
    assert np.allclose(after.data.baseline_pct[moved], before.data.baseline_pct[moved])
    assert after.data.loc[after.data.strategy.eq("scenario0"), "gain"].eq(1).all()
    # Each draw pools its references on both halves, then divides: the gain is the
    # mean of the per-draw ratios, never the ratio of the two means.
    cell = after.data.set_index(["cohort", "strategy", "pii_type"]).loc[
        ("Scrubbers", "openpipe", "phone_number")
    ]
    assert np.isclose(cell.mia_pct, 19.0) and np.isclose(cell.baseline_pct, 7.5)
    assert np.isclose(cell.gain, np.mean([(18 + d) / (6.5 + d) for d in range(3)]))
    assert before.sources != after.sources
    # Both CSVs, the one transfer CSV they share, and the measured detection YAML.
    assert len(after.sources) == 4
    # Each input is read once, and only the replaced one is read again.
    assert data.csv_reads == 4
    table_mia_detection_relation(data, **options)
    assert data.csv_reads == 4


@pytest.mark.parametrize("name", list(PLOTS))
def test_mia_figures_and_tables_export_from_live_inputs(mia_inputs, name):
    data = MIAData(mia_inputs["config"])
    result = render_one(name, data, mia_inputs["recipe"], output=mia_inputs["output"],
                        kind="both", formats=["png", "pdf", "svg"])
    for path in result["paths"]:
        assert Path(path).stat().st_size > 100
    sidecar = json.loads((mia_inputs["output"] / f"{name}.plot.json").read_text())
    assert sidecar["selected_input_sha256"]
    assert "mia_data.py" in sidecar["code_sha256"]
    assert "no inference" in sidecar["validation_scope"]
    assert not (mia_inputs["root"] / "bundle.json").exists()


def test_no_visual_renders_every_one_of_them_from_one_warm_cache(mia_inputs, capsys):
    args = parser().parse_args(["paper", "--family", "mia", "--config", str(mia_inputs["config"]),
                                "--recipe", str(mia_inputs["recipe"]),
                                "--output", str(mia_inputs["output"]), "--formats", "png"])
    assert args.visual is None
    run(args)
    rendered = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [result["visual"] for result in rendered] == list(PLOTS)
    for result in rendered:
        assert Path(result["paths"][0]).stat().st_size > 100
    # One family, one cache: the rewrite visual selects the CSV the scrubber
    # visual already parsed, so rendering everything reads each input once.
    assert rendered[0]["csv_reads"] > 0 and rendered[1]["csv_reads"] == 0


def test_watching_without_a_visual_rerenders_all_of_them(mia_inputs):
    log = mia_inputs["output"].parent / "watch_all.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "paper", "--family", "mia",
               "--config", str(mia_inputs["config"]), "--recipe", str(mia_inputs["recipe"]),
               "--output", str(mia_inputs["output"]), "--formats", "png", "--watch"]
    images = [mia_inputs["output"] / f"{name}.png" for name in PLOTS]
    with log.open("w") as stdout:
        process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT)

        def wait_for(predicate):
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                assert process.poll() is None, log.read_text()
                if predicate():
                    return
                time.sleep(0.1)
            pytest.fail(log.read_text())

        try:
            wait_for(lambda: all(image.exists() for image in images))
            assert f"all {len(images)} visuals" in log.read_text()
            stamps = [image.stat().st_mtime_ns for image in images]
            # One save of the shared recipe rerenders every visual reading it.
            mia_inputs["recipe"].write_text(mia_inputs["recipe"].read_text() + "\n")
            wait_for(lambda: all(image.stat().st_mtime_ns != stamp
                                 for image, stamp in zip(images, stamps)))
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def test_recipe_watch_updates_from_csv_and_recovers_from_invalid_yaml(mia_inputs):
    log = mia_inputs["output"].parent / "watch.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "paper",
               "--visual", "mia_scrubber_detection_relation", "--config", str(mia_inputs["config"]),
               "--recipe", str(mia_inputs["recipe"]), "--output", str(mia_inputs["output"]), "--watch"]
    with log.open("w") as stdout:
        process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT)
        def wait_for(predicate):
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                assert process.poll() is None, log.read_text()
                if predicate():
                    return
                time.sleep(0.1)
            pytest.fail(log.read_text())
        try:
            image = mia_inputs["output"] / "mia_scrubber_detection_relation.png"
            wait_for(image.exists)
            recipe = mia_inputs["recipe"].read_text()
            mia_inputs["recipe"].write_text("version: [")
            wait_for(lambda: "Preview unchanged:" in log.read_text())
            old = image.stat().st_mtime_ns
            mia_inputs["recipe"].write_text(recipe)
            wait_for(lambda: image.stat().st_mtime_ns != old)
            old = image.stat().st_mtime_ns
            path = mia_inputs["source"] / "scrub_raw.csv"
            frame = pd.read_csv(path)
            frame["score"] += 7
            frame.to_csv(path, index=False)
            wait_for(lambda: image.stat().st_mtime_ns != old)
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
