"""Prepared MIA data, notebook calculations, live updates and paper exports."""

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

from src.edit_regen.visualization.data import DataError, load_config as load_vae_config
from src.edit_regen.visualization.mia import (
    PLOTS,
    table_mia_detection_relation,
    table_mia_rmia_detection_relation,
)
from src.edit_regen.visualization.mia_data import (
    MIAData,
    attack_metrics,
    load_config as load_mia_config,
    normalize_results,
    pool_pairs,
    scenario,
)
from src.edit_regen.visualization.paper import render_one


def _csv_rows(models, *, explicit=True):
    rows = []
    for model in models:
        for pii in ("email", "phone_number"):
            for ref in range(4):
                for draw in range(3):
                    rows.append(dict(model=model, dataset=model, pii_type=pii,
                                     ref_idx=ref, bootstrap_idx=draw, score=10 + 2 * ref + draw))
    frame = pd.DataFrame(rows)
    return frame if explicit else frame.drop(columns="bootstrap_idx")


@pytest.fixture
def mia_inputs(tmp_path):
    source = tmp_path / "processed"
    source.mkdir()
    root = tmp_path / "plot_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    scrub = _csv_rows(["privasis_scenario0", "privasis_openpipe", "privasis_privasis"])
    scrub = scrub[~((scrub.model == "privasis_openpipe") & (scrub.pii_type == "email"))]
    scrub.to_csv(source / "scrub.csv", index=False)
    # The rewrite treatment repeats the baseline rows of the scrubber CSV verbatim.
    rewritten = _csv_rows(["privasis_scenario0", "privasis_rewritten_regen",
                           "privasis_rewritten_anonymizer_4b"])
    rewritten.to_csv(source / "rewritten.csv", index=False)
    # One score column per metric: the layout multi-metric relations require.
    for frame, name in ((scrub, "scrub_wide.csv"), (rewritten, "rewritten_wide.csv")):
        frame.assign(**{"AUC": frame.score + 1, "TPR@5%FPR": frame.score}).drop(columns="score").to_csv(
            source / name, index=False
        )
    def _pickles(directory, strategy):
        directory.mkdir(parents=True)
        for part in ("members", "non_members"):
            rows, index = [], []
            for pii in ("email", "phone_number"):
                for i in range(8):
                    labels = np.array([-1, 1, 1, -1]) * (-1 if i % 2 else 1)
                    # Overlapping loss distributions with reference-pair complements.
                    losses = np.array([[4 + ref / 5 + i / 3 + label / 2, 0.2]
                                       for ref, label in enumerate(labels)])
                    rows.append(dict(pii_losses=losses, in_out=labels, conversation="not exported"))
                    index.append((f"{part}-{i}", pii))
            pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["user_id", "pii_type"])).to_pickle(
                directory / f"privasis_{strategy}_{part}.pkl"
            )

    for strategy in ("scenario0", "openpipe"):
        _pickles(source / f"olmo_privasis_{strategy}", strategy)
    # Nested, so the tag split's live/*/*_members.pkl leaves the rewriter alone.
    _pickles(source / "rewritten" / "olmo_privasis_rewritten_regen", "rewritten_regen")
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({
        "version": 1,
        "rates": {pii: {"scenario0": 0.0, "openpipe": rate, "privasis": 0.95,
                        "privasis_cleaner": 0.5, "regen": 0.99, "anonymizer_4b": 0.9}
                  for pii, rate in [("email", 0.96), ("phone_number", 0.69)]},
    }))
    config = tmp_path / "catalog.yaml"
    config.write_text(yaml.safe_dump(dict(version=1, repository_root=str(tmp_path),
        data_root=str(root), output_root=str(tmp_path / "out"), detection_rates=str(detection))))
    loss = dict(members_glob="live/*/*_members.pkl", resamples=5, num_refs=4,
                sample_fraction=0.95, seed=42)
    csvs = {"Scrubbers": "live/scrub.csv", "Random": "live/scrub.csv"}
    rewrite = {"csvs": {"Rewriters": ["live/rewritten.csv", "live/scrub.csv"]},
               "strategies": ["scenario0", "privasis", "regen", "anonymizer_4b"],
               "hide_detection": [], "hide_regen": False, "panels": "pii_type", "pair_pooling": True}
    rewrite_members = {"Rewriters": ["live/olmo_privasis_scenario0/*_members.pkl",
                                     "live/rewritten/*/*_members.pkl"]}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "version": 1,
        "shared": {"formats": ["png"], "style": {"width_pt": 480, "dpi": 72, "annotate": True}},
        "visuals": {
            "mia_detection_by_reference": {**loss, "metrics": ["AUC", "TPR@5%FPR"],
                                           "members_globs": {"Scrubbers": loss["members_glob"], "Random": loss["members_glob"]}},
            "mia_rewrite_detection_by_reference": {
                **loss, "hide_detection": [], "members_globs": rewrite_members},
            "mia_rmia_detection_relation": {"csvs": csvs},
            "mia_rmia_detection_relation_by_metric": {"csvs": {"Scrubbers": "live/scrub_wide.csv", "Random": "live/scrub_wide.csv"},
                                                      "metrics": ["AUC", "TPR@5%FPR"]},
            "mia_rewrite_detection_relation": rewrite,
            "mia_rewrite_detection_relation_by_metric": {
                **rewrite, "metrics": ["AUC", "TPR@5%FPR"],
                "csvs": {"Rewriters": ["live/rewritten_wide.csv", "live/scrub_wide.csv"]}},
        },
    }))
    return dict(config=config, recipe=recipe, source=source, root=root, output=tmp_path / "out",
                loss=loss, csvs=csvs, rewrite=rewrite, rewrite_members=rewrite_members)


def test_default_mia_catalog_uses_shared_plot_data_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_mia_config()["data_root"] == load_vae_config()["data_root"] / "mia"


@pytest.mark.parametrize("explicit", [False, True])
def test_pair_pooling_matches_notebook_but_aligns_explicit_ids(explicit):
    raw = _csv_rows(["privasis_openpipe"], explicit=explicit)
    if explicit:
        raw = raw.sample(frac=1, random_state=17)
    pooled = pool_pairs(normalize_results(raw, metric="TPR@5%FPR"))
    assert len(pooled) == 12
    for row in pooled.itertuples():
        assert row.score == 11 + 4 * row.pair_idx + row.bootstrap_idx
    assert set(pooled.bootstrap_alignment) == {
        "bootstrap_idx" if explicit else "within-reference row order"
    }


def test_missing_reference_draw_and_duplicate_ids_are_rejected():
    raw = _csv_rows(["privasis_openpipe"])
    with pytest.raises(DataError, match="both adjacent references"):
        pool_pairs(normalize_results(raw.iloc[1:], metric="AUC"))
    with pytest.raises(DataError, match="Duplicate"):
        normalize_results(pd.concat([raw, raw.iloc[:1]]), metric="AUC")


@pytest.mark.parametrize("model,expected", [
    ("privasis_scenario0", "scenario0"),
    ("olmo_privasis_privacy_filter", "privacy_filter"),
    ("privasis_random_privasis_cleaner", "privasis_cleaner"),
    ("privasis_rewritten_anonymizer_4b", "anonymizer_4b"),
    ("olmo_privasis_rewritten_regen", "regen"),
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


def test_roc_ties_and_interpolation_match_producer_definition():
    assert attack_metrics([2, 2, 1, 1], [1, 1, 0, 0]) == {
        "AUC": 100.0, "TPR@1%FPR": 100.0, "TPR@5%FPR": 100.0,
    }
    assert attack_metrics([1, 1, 1, 1], [1, 0, 1, 0]) == {
        "AUC": 50.0, "TPR@1%FPR": 1.0, "TPR@5%FPR": 5.0,
    }
    result = attack_metrics([4, 3, 2, 1], [1, 0, 1, 0])
    assert result == {"AUC": 75.0, "TPR@1%FPR": 50.0, "TPR@5%FPR": 50.0}
    assert all(np.isnan(v) for v in attack_metrics([1, 2], [1, 1]).values())


def test_privasis_detection_is_loaded_but_withheld_by_default(mia_inputs):
    data = MIAData(mia_inputs["config"])
    rates = data.detection().set_index(["strategy", "pii_type"])
    assert rates.loc[("privasis", "email"), "detection_pct"] == 95
    table = table_mia_rmia_detection_relation(data, csvs={"Scrubbers": "live/scrub.csv"})
    hidden = table.data
    assert hidden.loc[hidden.strategy == "privasis", "detection_pct"].isna().all()
    assert hidden.loc[hidden.strategy == "privasis", "mean_pct"].notna().all()
    assert hidden.loc[hidden.strategy == "scenario0", "detection_pct"].eq(0).all()
    shown = table_mia_rmia_detection_relation(
        data, csvs={"Scrubbers": "live/scrub.csv"}, hide_detection=[]
    )
    assert shown.data.loc[shown.data.strategy == "privasis", "detection_pct"].eq(95).all()
    assert "withheld from this visual: privasis" in table.caption
    assert "withheld" not in shown.caption


def test_detection_remains_known_when_a_measurement_is_missing(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_rmia_detection_relation(data, csvs={"Scrubbers": "live/scrub.csv"})
    row = table.data.set_index(["strategy", "pii_type"]).loc[("openpipe", "email")]
    assert np.isnan(row.mean_pct)
    assert row.detection_pct == 96.0
    assert row.valid_draws == 0
    assert "N/A" in table.latex()


def test_pooled_cohort_counts_a_shared_baseline_once(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_rmia_detection_relation(data, **mia_inputs["rewrite"])
    frame = table.data.set_index(["strategy", "pii_type"])
    assert set(table.data.cohort) == {"Rewriters"}
    # Both CSVs carry the same 12 baseline draws per PII type; pooling keeps 6 pairs.
    assert frame.loc[("scenario0", "email"), "valid_draws"] == 6
    assert frame.loc[("regen", "email"), "valid_draws"] == 6
    assert frame.loc[("regen", "email"), "detection_pct"] == 99
    assert frame.loc[("privasis", "email"), "detection_pct"] == 95
    conflicting = pd.read_csv(mia_inputs["source"] / "rewritten.csv")
    conflicting.loc[conflicting.model == "privasis_scenario0", "score"] += 1
    conflicting.to_csv(mia_inputs["source"] / "conflict.csv", index=False)
    with pytest.raises(DataError, match="disagree"):
        table_mia_rmia_detection_relation(
            data, csvs={"Rewriters": ["live/conflict.csv", "live/scrub.csv"]}
        )


def test_rewrite_panels_name_every_strategy_in_paper_order(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_rewrite_detection_relation"](data, **mia_inputs["rewrite"])
    try:
        assert [ax.get_title() for ax in plot.axes.flat] == ["Email", "Phone Number"]
        labels = [text.get_text() for text in plot.figure.legends[0].get_texts()]
        assert labels == ["No scrubbing", "ReGen", "PrivASIS", "Anonymizer 4B"]
    finally:
        plot.close()


def test_regen_is_withheld_from_rewrite_visuals_but_still_loads(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = {k: v for k, v in mia_inputs["rewrite"].items() if k != "hide_regen"}
    default = table_mia_rmia_detection_relation(data, **options)
    assert "regen" not in set(default.data.strategy)
    assert "ReGen is measured but withheld" in default.caption
    assert data.results("live/rewritten.csv", metric="TPR@5%FPR").strategy.eq("regen").any()
    shown = table_mia_rmia_detection_relation(data, **options, hide_regen=False)
    assert shown.data.strategy.eq("regen").any()
    assert "withheld" not in shown.caption
    attack = dict(members_globs=mia_inputs["rewrite_members"], **mia_inputs["loss"])
    assert set(table_mia_detection_relation(data, **attack).data.strategy) == {"scenario0"}
    assert table_mia_detection_relation(data, **attack, hide_regen=False).data.strategy.eq("regen").any()
    with pytest.raises(ValueError, match="hide_regen"):
        table_mia_rmia_detection_relation(data, **options, hide_regen="yes")


def test_pickle_membership_sign_and_resampling_are_reproducible(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = mia_inputs["loss"]
    first = data.loss_trials(**options)
    assert set(first.member_samples) == {8}
    assert set(first.samples) == {16}
    assert first.AUC.mean() > 50
    data.begin()
    second = data.loss_trials(**options)
    pd.testing.assert_frame_equal(first, second)
    assert data.pickle_reads == 4
    assert "conversation" not in first and "user_id" not in first

    # Independently reconstruct the notebook's first resample of one group.
    p = mia_inputs["source"] / "olmo_privasis_openpipe"
    frame = pd.concat([pd.read_pickle(p / f"privasis_openpipe_{part}.pkl")
                       for part in ("members", "non_members")]).reset_index()
    frame = frame[frame.pii_type == "email"]
    losses = np.stack(frame.pii_losses.apply(lambda a: a.sum(axis=1)))
    labels = np.stack(frame.in_out) == -1
    indices = np.random.RandomState(42).permutation(len(frame))[:int(0.95 * len(frame))]
    expected = attack_metrics(-losses[indices, 0], labels[indices, 0])
    row = first[(first.strategy == "openpipe") & (first.pii_type == "email")
                & (first.ref_idx == 0) & (first.bootstrap_idx == 0)].iloc[0]
    for key, value in expected.items():
        assert row[key] == value


def test_member_globs_pool_producers_without_reusing_a_cached_selection(mia_inputs):
    data = MIAData(mia_inputs["config"])
    both = data.loss_trials(**mia_inputs["loss"])
    assert set(both.strategy) == {"scenario0", "openpipe"}
    one = data.loss_trials(
        **{**mia_inputs["loss"], "members_glob": ["live/olmo_privasis_openpipe/*_members.pkl"]}
    )
    assert set(one.strategy) == {"openpipe"}
    pd.testing.assert_frame_equal(
        one.reset_index(drop=True), both[both.strategy == "openpipe"].reset_index(drop=True)
    )
    pooled = data.loss_trials(
        **{**mia_inputs["loss"],
           "members_glob": [f"live/olmo_privasis_{s}/*_members.pkl" for s in ("scenario0", "openpipe")]}
    )
    pd.testing.assert_frame_equal(pooled, both)
    with pytest.raises(ValueError, match="unique nonempty list"):
        data.loss_trials(**{**mia_inputs["loss"], "members_glob": []})


def test_loss_exclusions_and_detection_joins_use_names(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_detection_relation(data, **mia_inputs["loss"], exclude={"openpipe": ["email"]})
    assert not ((table.data.strategy == "openpipe") & (table.data.pii_type == "email")).any()
    assert table.data.loc[table.data.strategy == "scenario0", "detection_pct"].eq(0).all()
    assert table.data.loc[table.data.strategy == "openpipe", "detection_pct"].eq(69).all()
    assert table.parameters["metric"] == "AUC"
    assert "openpipe: email" in table.caption


def test_prepared_whole_text_losses_and_invalid_membership(mia_inputs):
    directory = mia_inputs["source"] / "whole_text"
    directory.mkdir()
    rows = []
    for i in range(8):
        labels = np.array([-1, 1]) * (-1 if i % 2 else 1)
        rows.append(dict(all_token_losses=np.array([[1 + label / 2, 0.2] for label in labels]), in_out=labels))
    frame = pd.DataFrame(rows, index=pd.Index(range(8), name="original_idx"))
    for part in ("members", "non_members"):
        frame.to_pickle(directory / f"text_{part}.pkl")
    data = MIAData(mia_inputs["config"])
    options = dict(members_glob="live/whole_text/*_members.pkl", signal_column="all_token_losses",
                   num_refs=2, resamples=3)
    trials = data.loss_trials(**options)
    assert set(trials.pii_type) == {"all_tokens"}
    assert trials.AUC.eq(100).all()
    frame.iloc[0, frame.columns.get_loc("in_out")] = np.array([0, 1])
    frame.to_pickle(directory / "text_members.pkl")
    with pytest.raises(DataError, match="Malformed"):
        data.loss_trials(**options)


def test_unknown_loss_selection_does_not_silently_drop_requested_data(mia_inputs):
    data = MIAData(mia_inputs["config"])
    with pytest.raises(DataError, match="Unavailable strategies"):
        data.loss_trials(**mia_inputs["loss"], strategies=["scenario0", "typo"])
    with pytest.raises(DataError, match="Unavailable PII types"):
        data.loss_trials(**mia_inputs["loss"], pii_types=["email", "typo"])


def test_live_symlink_updates_invalidate_only_selected_inputs(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = dict(csvs={"Scrubbers": "live/scrub.csv"}, pair_pooling=False)
    before = table_mia_rmia_detection_relation(data, **options)
    stamp = data.watch_stamp()
    path = mia_inputs["source"] / "scrub.csv"
    frame = pd.read_csv(path)
    frame["score"] += 5
    frame.to_csv(path, index=False)
    assert stamp != data.watch_stamp()
    after = table_mia_rmia_detection_relation(data, **options)
    measured = after.data.mean_pct.notna()
    assert np.allclose(after.data.mean_pct[measured], before.data.mean_pct[measured] + 5)
    assert before.sources != after.sources
    assert data.csv_reads == 2
    assert data.pickle_reads == 0
    table_mia_rmia_detection_relation(data, **options)
    assert data.csv_reads == 2


@pytest.mark.parametrize("name", list(PLOTS))
def test_mia_figures_and_tables_export_without_vae_snapshot(mia_inputs, name):
    data = MIAData(mia_inputs["config"])
    result = render_one(name, data, mia_inputs["recipe"], output=mia_inputs["output"],
                        kind="both", formats=["png", "pdf", "svg"])
    for path in result["paths"]:
        assert Path(path).stat().st_size > 100
    sidecar = json.loads((mia_inputs["output"] / f"{name}.plot.json").read_text())
    assert sidecar["selected_input_sha256"]
    assert "mia_data.py" in sidecar["code_sha256"]
    assert "no inference" in sidecar["validation_scope"]
    csv = (mia_inputs["output"] / f"{name}.csv").read_text()
    assert "not exported" not in csv
    assert not (mia_inputs["root"] / "bundle.json").exists()


def test_detection_relation_can_facet_by_reference(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_detection_by_reference"](data, **mia_inputs["loss"], panels="reference", columns=3)
    try:
        # Four references plus the pooled row, wrapped into the requested columns.
        assert plot.axes.shape == (2, 3)
        visible = [ax for ax in plot.axes.flat if ax.get_visible()]
        assert [ax.get_title() for ax in visible] == [*(f"Target Model Index {i}" for i in range(4)), "All Models"]
        assert all("AUC" in ax.get_ylabel() for ax in visible)
        pooled = plot.data[plot.data.ref_idx.eq("all")]
        assert set(pooled.strategy) == {"scenario0", "openpipe"}
        assert pooled.valid_draws.eq(4 * mia_inputs["loss"]["resamples"]).all()
    finally:
        plot.close()


def test_detection_relation_compares_treatments_per_metric(mia_inputs):
    data = MIAData(mia_inputs["config"])
    plot = PLOTS["mia_detection_by_reference"](
        data, **mia_inputs["loss"], metrics=["AUC", "TPR@5%FPR"],
        members_globs={"Scrubbers": mia_inputs["loss"]["members_glob"], "Random": mia_inputs["loss"]["members_glob"]},
    )
    try:
        assert plot.axes.shape == (2, 2)  # treatments × metrics
        assert [ax.get_title() for ax in plot.axes[0]] == ["AUC", "TPR@5%FPR"]
        assert [ax.get_ylabel() for ax in plot.axes[:, 0]] == ["Scrubbers (%)", "Random (%)"]
        assert set(plot.data.metric) == {"AUC", "TPR@5%FPR"} and set(plot.data.cohort) == {"Scrubbers", "Random"}
    finally:
        plot.close()


def test_recipe_watch_updates_from_csv_and_recovers_from_invalid_yaml(mia_inputs):
    log = mia_inputs["output"].parent / "watch.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "paper",
               "--visual", "mia_rmia_detection_relation", "--config", str(mia_inputs["config"]),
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
            image = mia_inputs["output"] / "mia_rmia_detection_relation.png"
            wait_for(image.exists)
            recipe = mia_inputs["recipe"].read_text()
            mia_inputs["recipe"].write_text("version: [")
            wait_for(lambda: "Preview unchanged:" in log.read_text())
            old = image.stat().st_mtime_ns
            mia_inputs["recipe"].write_text(recipe)
            wait_for(lambda: image.stat().st_mtime_ns != old)
            old = image.stat().st_mtime_ns
            path = mia_inputs["source"] / "scrub.csv"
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


def test_rmia_detection_comparisons_join_named_strategies(mia_inputs):
    raw = _csv_rows(["privasis_random_openpipe", "privasis_random_privasis_cleaner"])
    raw.sample(frac=1, random_state=7).to_csv(mia_inputs["source"] / "random.csv", index=False)
    data = MIAData(mia_inputs["config"])
    table = table_mia_rmia_detection_relation(data, csvs={"Scrubbers": "live/scrub.csv", "Random": "live/random.csv"})
    frame = table.data
    assert frame.loc[frame.strategy == "privasis_cleaner", "detection_pct"].isna().all()
    assert frame.loc[(frame.strategy == "openpipe") & (frame.pii_type == "email"), "detection_pct"].eq(96).all()
    assert frame.loc[(frame.cohort == "Scrubbers") & (frame.strategy == "privasis_cleaner"), "mean_pct"].isna().all()
    assert len(table.sources) == 3  # Both CSVs and measured detection YAML.
    assert table.parameters["error_scale"] == 1.96
