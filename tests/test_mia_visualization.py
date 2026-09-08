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
    gaussian_density,
    table_mia_detection_relation,
    table_mia_language_losses,
    table_mia_loss_attack,
    table_mia_loss_comparison,
    table_mia_loss_differences,
    table_mia_membership_losses,
    table_mia_redaction,
    table_mia_rmia_detection_relation,
    table_mia_scrubbers,
)
from src.edit_regen.visualization.mia_data import (
    MIAData,
    attack_metrics,
    load_config as load_mia_config,
    normalize_results,
    pool_pairs,
    scenario,
)
from src.edit_regen.visualization.paper import read_recipe, render_one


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
    _csv_rows(["scenario 0", "_half", "_95_de_regen", "_95_new_strategy"], explicit=False).to_csv(source / "onion.csv", index=False)
    scrub = _csv_rows(["privasis_scenario0", "privasis_openpipe"])
    scrub = scrub[~((scrub.model == "privasis_openpipe") & (scrub.pii_type == "email"))]
    scrub.to_csv(source / "scrub.csv", index=False)
    # One score column per metric: the layout multi-metric relations require.
    scrub.assign(**{"AUC": scrub.score + 1, "TPR@5%FPR": scrub.score}).drop(columns="score").to_csv(
        source / "scrub_wide.csv", index=False
    )
    for strategy in ("scenario0", "openpipe"):
        directory = source / f"olmo_privasis_{strategy}"
        directory.mkdir()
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
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({
        "version": 1,
        "rates": {pii: {"scenario0": 0.0, "openpipe": rate}
                  for pii, rate in [("email", 0.96), ("phone_number", 0.69)]},
    }))
    config = tmp_path / "catalog.yaml"
    config.write_text(yaml.safe_dump(dict(version=1, repository_root=str(tmp_path),
        data_root=str(root), output_root=str(tmp_path / "out"), detection_rates=str(detection))))
    loss = dict(members_glob="live/*/*_members.pkl", resamples=5, num_refs=4,
                sample_fraction=0.95, seed=42)
    cohorts = {label: [f"live/olmo_privasis_{strategy}/privasis_{strategy}_{part}.pkl"
                      for part in ("members", "non_members")]
               for label, strategy in (("Baseline", "scenario0"), ("Scrubbed", "openpipe"))}
    csvs = {"Scrubbers": "live/scrub.csv", "Random": "live/scrub.csv"}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "version": 1,
        "shared": {"formats": ["png"], "style": {"width_pt": 480, "dpi": 72, "annotate": True}},
        "visuals": {
            "mia_redaction": {"csv": "live/onion.csv", "pii_types": ["email"], "strategies": ["de_regen"]},
            "mia_scrubbers": {"csv": "live/scrub.csv"},
            "mia_loss_attack": loss,
            "mia_detection_relation": {**loss, "metric": "AUC"},
            "mia_detection_by_reference": {**loss, "metrics": ["AUC", "TPR@5%FPR"],
                                           "members_globs": {"Scrubbers": loss["members_glob"], "Random": loss["members_glob"]}},
            "mia_rmia_comparison": {"csvs": csvs},
            "mia_rmia_detection_relation": {"csvs": csvs},
            "mia_rmia_detection_relation_by_metric": {"csvs": {"Scrubbers": "live/scrub_wide.csv", "Random": "live/scrub_wide.csv"},
                                                      "metrics": ["AUC", "TPR@5%FPR"]},
            "mia_loss_comparison": {"members_globs": {"Scrubbers": loss["members_glob"], "Random": loss["members_glob"]},
                                    "pii_types": "all", "strategies": "all"},
            "mia_language_losses": {"cohorts": cohorts, "pii_types": "all", "grid_size": 32},
            "mia_scrubber_losses": {"cohorts": cohorts, "grid_size": 32},
            "mia_membership_losses": {"cohorts": cohorts, "grid_size": 32},
            "mia_loss_differences": {"cohorts": cohorts, "comparisons": {"Change": ["Baseline", "Scrubbed"]}},
        },
    }))
    return dict(config=config, recipe=recipe, source=source, root=root,
                output=tmp_path / "out", loss=loss, cohorts=cohorts, csvs=csvs)


def test_default_mia_catalog_uses_shared_plot_data_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_mia_config()["data_root"] == load_vae_config()["data_root"] / "mia"


@pytest.mark.parametrize("explicit", [False, True])
def test_pair_pooling_matches_notebook_but_aligns_explicit_ids(explicit):
    raw = _csv_rows(["_half"], explicit=explicit)
    if explicit:
        raw = raw.sample(frac=1, random_state=17)
    normalized = normalize_results(raw, metric="TPR@5%FPR", family="redaction")
    pooled = pool_pairs(normalized)
    assert len(pooled) == 12
    for row in pooled.itertuples():
        assert row.score == 11 + 4 * row.pair_idx + row.bootstrap_idx
    assert set(pooled.bootstrap_alignment) == {
        "bootstrap_idx" if explicit else "within-reference row order"
    }


def test_missing_reference_draw_and_duplicate_ids_are_rejected():
    raw = _csv_rows(["_half"])
    with pytest.raises(DataError, match="both adjacent references"):
        pool_pairs(normalize_results(raw.iloc[1:], metric="AUC", family="redaction"))
    with pytest.raises(DataError, match="Duplicate"):
        normalize_results(pd.concat([raw, raw.iloc[:1]]), metric="AUC", family="redaction")


@pytest.mark.parametrize("model,expected", [
    ("scenario 0", ("scenario0", 0)), ("_half", ("redacted", 50)),
    ("_95_jap_regen", ("jap_regen", 95)), ("_25_new_method", ("new_method", 25)),
])
def test_redaction_labels_support_new_strategies(model, expected):
    assert scenario(model, family="redaction") == expected


def test_random_scrubber_names_are_not_conflated_with_other_methods():
    assert scenario("privasis_random_privasis_cleaner", family="scrubber")[0] == "privasis_cleaner"
    assert scenario("olmo_privasis_privacy_filter", family="scrubber")[0] == "privacy_filter"


def test_score_units_and_declared_metric_are_validated():
    raw = _csv_rows(["_half"])
    with pytest.raises(DataError, match="does not contain metric"):
        normalize_results(raw.assign(metric="AUC"), metric="TPR@5%FPR", family="redaction")
    with pytest.raises(DataError, match="percent"):
        normalize_results(raw.assign(score=101), metric="AUC", family="redaction")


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


def test_scrubber_detection_remains_known_when_mia_is_missing(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_scrubbers(data, csv="live/scrub.csv")
    row = table.data.set_index(["strategy", "pii_type"]).loc[("openpipe", "email")]
    assert np.isnan(row.mean_pct)
    assert row.detection_pct == 96.0
    assert row.valid_draws == 0
    assert "N/A" in table.latex()
    selected = table_mia_scrubbers(
        data, csv="live/scrub.csv", pii_types=["email"], strategies=["openpipe"]
    )
    assert len(selected.data) == 1
    assert np.isnan(selected.data.iloc[0].mean_pct)
    assert selected.data.iloc[0].detection_pct == 96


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
    before = table_mia_redaction(data, csv="live/onion.csv")
    stamp = data.watch_stamp()
    path = mia_inputs["source"] / "onion.csv"
    frame = pd.read_csv(path)
    frame["score"] += 5
    frame.to_csv(path, index=False)
    assert stamp != data.watch_stamp()
    after = table_mia_redaction(data, csv="live/onion.csv")
    assert np.allclose(after.data.mean_pct, before.data.mean_pct + 5)
    assert before.sources != after.sources
    assert data.csv_reads == 2
    assert data.pickle_reads == 0
    table_mia_redaction(data, csv="live/onion.csv")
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
    plot = PLOTS["mia_detection_relation"](data, **mia_inputs["loss"], panels="reference", columns=3)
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
               "--visual", "mia_redaction", "--config", str(mia_inputs["config"]),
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
            image = mia_inputs["output"] / "mia_redaction.png"
            wait_for(image.exists)
            recipe = mia_inputs["recipe"].read_text()
            mia_inputs["recipe"].write_text("version: [")
            wait_for(lambda: "Preview unchanged:" in log.read_text())
            old = image.stat().st_mtime_ns
            mia_inputs["recipe"].write_text(recipe)
            wait_for(lambda: image.stat().st_mtime_ns != old)
            old = image.stat().st_mtime_ns
            path = mia_inputs["source"] / "onion.csv"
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


def _raw_cohort(inputs, label):
    return pd.concat([pd.read_pickle(inputs["root"] / path) for path in inputs["cohorts"][label]])


def test_explicit_prepared_cohorts_support_combined_files_and_token_mean(mia_inputs):
    data = MIAData(mia_inputs["config"])
    raw = _raw_cohort(mia_inputs, "Baseline")
    combined = mia_inputs["source"] / "combined.pkl"
    raw.to_pickle(combined)
    projected = data.prepared("live/combined.pkl")
    assert len(projected) == len(raw)
    assert projected.sample_id.notna().all()
    assert "conversation" not in projected
    np.testing.assert_allclose(projected.out_token_mean, raw.apply(lambda r: r.pii_losses[r.in_out == 1].mean(), axis=1))
    np.testing.assert_allclose(projected.L_out, raw.apply(lambda r: r.pii_losses.sum(axis=1)[r.in_out == 1].mean(), axis=1))
    table = table_mia_language_losses(data, cohorts={"Combined": "live/combined.pkl"}, pii_types="all")
    assert table.data.samples.sum() == len(raw)
    assert not {"sample_id", "user_id", "conversation"} & set(table.data)
    with pytest.raises(DataError, match="same input"):
        data.prepared(["live/combined.pkl", combined])
    with pytest.raises(DataError, match="member splits"):
        data.loss_trials(members_glob="live/combined.pkl")
    combined.write_bytes(b"\x80\x05")
    with pytest.raises(DataError, match="Incomplete or invalid"):
        data.prepared("live/combined.pkl")


def test_gaussian_kde_normalizes_and_uses_scott_bandwidth():
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    grid, density, bandwidth = gaussian_density(values, grid_size=2001, cut=6)
    assert bandwidth == pytest.approx(np.sqrt(2.5) * 5 ** (-0.2))
    assert np.trapezoid(density, grid) == pytest.approx(1.0, abs=1e-8)
    np.testing.assert_allclose(density, density[::-1], atol=1e-14)
    assert gaussian_density(values, bandwidth_adjust=2)[2] == pytest.approx(2 * bandwidth)
    assert not len(gaussian_density([3, 3, 3])[0])
    with pytest.raises(ValueError, match="KDE"):
        gaussian_density(values, bandwidth_adjust=0)


def test_full_cohort_loss_attack_and_reference_membership_distributions(mia_inputs):
    data = MIAData(mia_inputs["config"])
    raw = _raw_cohort(mia_inputs, "Scrubbed")
    group = raw.loc[raw.index.get_level_values("pii_type") == "email"]
    losses = np.stack(group.pii_losses.apply(lambda a: a.sum(axis=1)))
    labels = np.stack(group.in_out)
    scores = [attack_metrics(-losses[:, ref], labels[:, ref] == -1)["TPR@5%FPR"] for ref in range(4)]
    comparison = table_mia_loss_comparison(data, members_globs={"Scrubbers": mia_inputs["loss"]["members_glob"]},
                                         pii_types="all", strategies=["openpipe"])
    row = comparison.data[comparison.data.pii_type == "email"].iloc[0]
    assert row.mean_pct == pytest.approx(np.mean(scores))
    assert row.std_pct == pytest.approx(np.std(scores, ddof=1))
    assert row.valid_draws == 4
    table = table_mia_membership_losses(data, cohorts={"Scrubbed": mia_inputs["cohorts"]["Scrubbed"]}, ref_idx=2)
    rows = table.data[table.data.pii_type == "email"].set_index("membership")
    assert rows.loc["Members", "samples"] == int((labels[:, 2] == -1).sum())
    assert rows.loc["Members", "mean"] == pytest.approx(losses[labels[:, 2] == -1, 2].mean())
    assert rows.attack_pct.eq(scores[2]).all()
    assert set(table.extra[".density.csv"]) == {"cohort", "pii_type", "membership", "loss", "density"}
    with pytest.raises(DataError, match="Reference 4"):
        table_mia_membership_losses(data, cohorts=mia_inputs["cohorts"], ref_idx=4)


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


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_matched_loss_changes_use_ids_and_not_row_order(mia_inputs, reduction):
    # Give every sample a different change, drop some rows, and shuffle both
    # splits so positional subtraction or cohort-mean subtraction is wrong.
    for path in mia_inputs["cohorts"]["Scrubbed"]:
        path = mia_inputs["root"] / path
        frame = pd.read_pickle(path).iloc[3:]
        for i in range(len(frame)):
            frame.iat[i, frame.columns.get_loc("pii_losses")] = frame.iloc[i].pii_losses + np.array([[i / 7], [0.5], [0.2], [1.3]])
        frame.sample(frac=1, random_state=11).to_pickle(path)
    before, after = [_raw_cohort(mia_inputs, name) for name in ("Baseline", "Scrubbed")]
    def reduced(frame):
        return pd.DataFrame({
            "L_in": frame.apply(lambda r: r.pii_losses.sum(axis=1)[r.in_out == -1].mean(), axis=1),
            "L_out": frame.apply(lambda r: r.pii_losses.sum(axis=1)[r.in_out == 1].mean(), axis=1),
            "LR": frame.apply(lambda r: getattr(r.pii_losses.sum(axis=1) * r.in_out, reduction)(), axis=1),
        })
    matched = reduced(before).join(reduced(after), how="inner", lsuffix="_before", rsuffix="_after")
    table = table_mia_loss_differences(MIAData(mia_inputs["config"]), cohorts=mia_inputs["cohorts"],
                                     comparisons={"Change": ["Baseline", "Scrubbed"]}, lr_reduction=reduction)
    for row in table.data.itertuples():
        group = matched.loc[matched.index.get_level_values("pii_type") == row.pii_type]
        expected = group[f"{row.statistic}_before"] - group[f"{row.statistic}_after"]
        if row.statistic == "LR":
            expected = -expected
        assert row.mean == pytest.approx(expected.mean())
        assert row.std == pytest.approx(expected.std())
        assert row.matched_samples == len(group)
    assert not {"sample_id", "user_id", "conversation"} & set(table.data)


def test_matched_comparisons_reject_ambiguous_ids_and_reference_masks(mia_inputs):
    data = MIAData(mia_inputs["config"])
    options = dict(cohorts=mia_inputs["cohorts"], comparisons={"Change": ["Baseline", "Scrubbed"]})
    path = mia_inputs["root"] / mia_inputs["cohorts"]["Scrubbed"][0]
    raw = pd.read_pickle(path)
    pd.concat([raw, raw.iloc[:1]]).to_pickle(path)
    with pytest.raises(DataError, match="Duplicate sample"):
        table_mia_loss_differences(data, **options)
    raw.iat[0, raw.columns.get_loc("in_out")] = -raw.iloc[0].in_out
    raw.to_pickle(path)
    with pytest.raises(DataError, match="membership/order differs"):
        table_mia_loss_differences(data, **options)
    raw.reset_index().drop(columns="user_id").to_pickle(path)
    with pytest.raises(DataError, match="require user_id or original_idx"):
        table_mia_loss_differences(data, **options)


def test_unmatched_loss_changes_report_difference_of_means(mia_inputs):
    data = MIAData(mia_inputs["config"])
    table = table_mia_loss_differences(data, cohorts=mia_inputs["cohorts"],
                                     comparisons={"Change": ["Baseline", "Scrubbed"]}, matched=False,
                                     lr_reduction="mean", lr_direction="before_minus_after")
    assert table.data["mean"].eq(0).all()
    assert table.data["std"].isna().all()
    assert table.data.matched_samples.isna().all()
