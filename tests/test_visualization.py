"""The paper figures: gain calculations, detection-rate joins, drawing, rendering and the watch loop."""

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
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("pyarrow")

from src.edit_regen.visualization import benchmark, combined, extraction, mia, panels, paper
from src.edit_regen.visualization.__main__ import main, parser, run
from src.edit_regen.visualization.data import DataError, LiveFiles, parse_detection_rates
from src.edit_regen.visualization.paper import Family, families
from src.edit_regen.visualization.style import REFERENCE_COLOR, PaperStyle

PII = ["email", "phone_number"]
RATES = {
    "nemotron": {pii: {"scenario0": 0.0, "openpipe": rate, "privasis": 0.95, "anonymizer_4b": 1.0, "presidio": 0.5}
                 for pii, rate in zip(PII, (0.96, 0.69))},
}  # fmt: skip


# --- MIA inputs: four references, three draws, score = base + 2 ref + draw -----------------


def _mia_rows(models, base=10):
    return pd.DataFrame(
        [
            dict(
                model=model,
                dataset=model,
                pii_type=pii,
                ref_idx=ref,
                bootstrap_idx=draw,
                score=base + 2 * ref + draw,
            )
            for model in models
            for pii in PII
            for ref in range(4)
            for draw in range(3)
        ]
    )


def _write_run(directory, name, frame, *, baseline, spelling):
    """A comparison CSV and its transfer sibling, whose scores vary with draw and reference alike."""
    transfer = frame[frame.dataset != baseline].assign(model=baseline)
    transfer["score"] = 5 + transfer.ref_idx + transfer.bootstrap_idx
    for part, rows in (("", frame), (f"_{spelling}_fn", transfer)):
        wide = rows.assign(
            **{
                "AUC": rows.score + 1,
                "TPR@1%FPR": rows.score / 2,
                "TPR@5%FPR": rows.score,
            }
        )
        wide.drop(columns="score").to_csv(directory / f"{name}{part}_raw.csv", index=False)


def _recipe(tmp_path, source, name, reader, recipe):
    """A panel family ``name`` read by ``reader`` from ``source``, linked as ``live``, in the test's recipe directory,
    beside a figures recipe of no figures."""
    root = tmp_path / f"{name}_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({"version": 1, "rates": RATES}))
    path = tmp_path / "recipes" / "panels" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = dict(version=1, reader=reader, data_root=str(root), detection_rates=str(detection))
    path.write_text(yaml.safe_dump({**header, **recipe}))
    if not (tmp_path / "recipes" / paper.FIGURES).exists():
        _figures(tmp_path / "recipes", {})
    return dict(root=root, detection=detection, recipe=path, config=tmp_path / "recipes")


def _figures(directory, figures):
    path = directory / paper.FIGURES
    path.write_text(yaml.safe_dump({"version": 1, "reader": "combined", "shared": {"style": {"dpi": 72}},
                                    "visuals": figures}, sort_keys=False))  # fmt: skip
    return path


def _data(module, inputs):
    return module.Reader(inputs["root"], detection_rates=inputs["detection"])


@pytest.fixture
def mia_inputs(tmp_path):
    source = tmp_path / "mia_source"
    source.mkdir()
    scrub = _mia_rows(["nemotron_scenario0", "nemotron_openpipe", "nemotron_privasis_cleaner",
                       "nemotron_anonymizer_4b", "nemotron_anonymizer_4b_masked"])  # fmt: skip
    # One measurement missing: openpipe's e-mail was never attacked.
    scrub = scrub[~(scrub.model.eq("nemotron_openpipe") & scrub.pii_type.eq("email"))]
    _write_run(
        source,
        "scrub",
        scrub,
        baseline="nemotron_scenario0",
        spelling="nemotron_scenario0",
    )
    random = _mia_rows(["nemotron_scenario0", "nemotron_random_openpipe", "nemotron_random_privasis_cleaner",
                        "nemotron_random_anonymizer_4b"], base=12)  # fmt: skip
    _write_run(
        source,
        "random",
        random,
        baseline="nemotron_scenario0",
        spelling="nemotron_scenario0",
    )
    # An older run spells the transfer CSV with the bare strategy.
    _write_run(source, "older", _mia_rows(["nemotron_scenario0", "nemotron_openpipe"]),
               baseline="nemotron_scenario0", spelling="scenario0")  # fmt: skip
    drawn = ["openpipe", "privasis", "anonymizer_4b"]
    family = _recipe(tmp_path, source, "mia", "mia", {
        "shared": {"pii_types": PII, "style": {"width_pt": 300, "dpi": 72}},
        "visuals": {
            "mia_joint_detection_relation": {"csv": "live/scrub_raw.csv", "strategies": drawn},
            "mia_joint_random_detection_relation": {
                "csv": "live/scrub_raw.csv", "reference_csv": "live/random_raw.csv", "strategies": drawn,
                "style": {"labels": {"reference": "Random Selection"}}},
        },
    })  # fmt: skip
    return dict(**family, source=source, output=tmp_path / "out", strategies=drawn)


def _mia_points(inputs, **options):
    return mia.points(_data(mia, inputs), pii_types=PII, **options)


@pytest.mark.parametrize("model,expected", [
    ("nemotron_scenario0", ("nemotron", "scenario0")),
    ("olmo_nemotron_privacy_filter", ("nemotron", "privacy_filter")),
    ("nemotron_random_openpipe", ("nemotron", "openpipe")),
    ("nemotron_rewritten_random_anonymizer_4b", ("nemotron", "anonymizer_4b")),
    ("nemotron_privasis_cleaner_masked", ("nemotron", "privasis_masked")),
    ("nemotron_gpt_privasis_cleaner_4b", ("nemotron_gpt", "privasis_cleaner_4b")),
    ("nemotron_qwen_scenario0", ("nemotron_qwen", "scenario0")),
    ("privasis_privasis", ("privasis", "privasis")),
    ("privasis_random_privasis_cleaner", ("privasis", "privasis")),
    ("olmo_privasis_rewritten_regen_text", ("privasis", "regen_text")),
    ("mystery", ("", "mystery")),
])  # fmt: skip
def test_model_labels_name_the_corpus_and_the_scrubber(model, expected):
    assert mia.model_label(model) == expected


def test_references_pool_within_a_draw_and_a_missing_one_is_refused():
    raw = _mia_rows(["nemotron_openpipe"]).sample(frac=1, random_state=17)
    raw = raw.assign(**{"TPR@5%FPR": raw.score, "baseline": 1.0})
    pooled = mia.pool_references(mia.normalize_results(raw, metric="TPR@5%FPR").assign(baseline=1.0))
    # Two PII types times three draws: the four references are one attack, not four.
    assert len(pooled) == 6 and "ref_idx" not in pooled
    assert (pooled.mia == 13 + pooled.bootstrap_idx).all()
    with pytest.raises(DataError, match="every reference for every draw"):
        mia.pool_references(mia.normalize_results(raw.iloc[1:], metric="TPR@5%FPR").assign(baseline=1.0))
    with pytest.raises(DataError, match="Duplicate"):
        mia.normalize_results(pd.concat([raw, raw.iloc[:1]]), metric="TPR@5%FPR")


def test_gain_is_the_mean_of_per_draw_ratios_at_the_recipes_metric(mia_inputs):
    frame = _mia_points(mia_inputs, csv="live/scrub_raw.csv",
                        strategies=[*mia_inputs["strategies"], "anonymizer_4b_masked"])  # fmt: skip
    cells = frame.set_index(["strategy", "pii_type"])
    cell = cells.loc[("openpipe", "phone_number")]
    # Each draw pools its references on both halves, then divides: the gain is
    # the mean of the per-draw ratios, never the ratio of the two means.
    assert np.isclose(cell.mia_pct, 14) and np.isclose(cell.baseline_pct, 7.5)
    assert np.isclose(cell.gain, np.mean([(13 + d) / (6.5 + d) for d in range(3)]))
    assert cell.draws == 3 and cell.gain_sd > 0
    auc = _mia_points(mia_inputs, csv="live/scrub_raw.csv", strategies=["openpipe"], metric="AUC")
    assert np.isclose(auc.gain.iloc[0], np.mean([(14 + d) / (7.5 + d) for d in range(3)]))
    # Rates join by corpus and name, floored at a 1% FNR; a masked twin reads its
    # rewriter's rate and the cleaner's second spelling its first.
    assert cell.detection_pct == 69
    assert cells.loc[("anonymizer_4b", "email"), "detection_pct"] == 99
    assert cells.loc[("anonymizer_4b_masked", "email"), "detection_pct"] == 99
    assert cells.loc[("privasis", "email"), "detection_pct"] == 95
    # The measurement that is missing has no point, and the baseline is drawn only when named.
    assert ("openpipe", "email") not in cells.index and "scenario0" not in set(frame.strategy)
    assert set(frame.layer) == {"treatment"}
    with pytest.raises(DataError, match="Unavailable strategy"):
        _mia_points(mia_inputs, csv="live/scrub_raw.csv", strategies=["piiranha"])


def test_excluded_cells_leave_only_their_own_points(mia_inputs):
    options = dict(csv="live/scrub_raw.csv", strategies=mia_inputs["strategies"])
    every = _mia_points(mia_inputs, **options).set_index(["strategy", "pii_type"]).index
    kept = _mia_points(mia_inputs, **options, exclude={"anonymizer_4b": ["email"]})
    assert set(every) - set(kept.set_index(["strategy", "pii_type"]).index) == {("anonymizer_4b", "email")}
    # A typo would silently draw everything, so a cell that is never drawn is refused.
    for typo in ({"piiranha": ["email"]}, {"anonymizer_4b": ["iban"]}):
        with pytest.raises(ValueError, match="exclude names no drawn point"):
            _mia_points(mia_inputs, **options, exclude=typo)


def test_a_list_of_csvs_gathers_treatments_run_apart_each_over_its_own_baseline(mia_inputs):
    _write_run(mia_inputs["source"], "rewrite", _mia_rows(["nemotron_scenario0", "nemotron_rewritten_presidio"], base=20),
               baseline="nemotron_scenario0", spelling="nemotron_scenario0")  # fmt: skip
    both = _mia_points(mia_inputs, csv=["live/rewrite_raw.csv", "live/scrub_raw.csv"], strategies=["presidio", "privasis"])
    for path, name in (("live/rewrite_raw.csv", "presidio"), ("live/scrub_raw.csv", "privasis")):
        alone = _mia_points(mia_inputs, csv=path, strategies=[name])
        pd.testing.assert_frame_equal(both[both.strategy.eq(name)].reset_index(drop=True), alone)
    # A treatment two of the runs carry has no one baseline to divide by.
    with pytest.raises(DataError, match="several"):
        _mia_points(mia_inputs, csv=["live/scrub_raw.csv", "live/random_raw.csv"], strategies=["openpipe"])


def test_an_option_goes_to_the_function_that_takes_it_and_a_typo_is_refused(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", strategies=["anonymizer_4b", "privasis"], pii_types=PII)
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


def test_a_transfer_csv_is_found_by_either_spelling_and_rates_are_keyed_by_corpus(mia_inputs):
    data = _data(mia, mia_inputs)
    assert data.transfer_csv("live/older_raw.csv", metric="AUC") == "live/older_scenario0_fn_raw.csv"
    assert data.transfer_csv("live/scrub_raw.csv", metric="AUC") == "live/scrub_nemotron_scenario0_fn_raw.csv"
    older = mia.points(data, csv="live/older_raw.csv", strategies=["openpipe"], pii_types=PII)
    assert older.detection_pct.tolist() == [96, 69] and older.corpus.eq("nemotron").all()
    with pytest.raises(DataError, match="keyed by corpus"):
        parse_detection_rates(yaml.safe_dump({"version": 1, "rates": {"elsewhere": {}}}).encode())


def test_a_reference_layer_is_drawn_behind_in_grey(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", reference_csv="live/random_raw.csv", pii_types=PII,
                   strategies=mia_inputs["strategies"])  # fmt: skip
    plot = mia.plot(
        data,
        style=PaperStyle(width_pt=300, dpi=72, labels={"reference": "Random Selection"}),
        **options,
    )
    (ax,) = plot.axes
    grey = [line for line in ax.lines if line.get_markeredgecolor() == REFERENCE_COLOR and len(line.get_xdata())]
    assert grey and all(line.get_zorder() == 1 and line.get_markerfacecolor() == "none" for line in grey)
    assert list(plot.legend) == [
        "Email",
        "Phone Number",
        "Random Selection",
        "No scrubbing",
    ]
    assert set(plot.data.layer) == {"treatment", "reference"}
    # The random run's own gains stand behind the treatment's at the same rates.
    back = plot.data[plot.data.layer.eq("reference")].set_index(["strategy", "pii_type"])
    assert np.isclose(back.loc[("openpipe", "phone_number"), "mia_pct"], 16)
    front = plot.data[plot.data.layer.eq("treatment")].set_index(["strategy", "pii_type"])
    assert front.detection_pct.eq(back.detection_pct.reindex(front.index)).all()
    plot.close()


def test_the_panel_spans_the_drawn_rates_and_holds_the_legend_in_its_corner(mia_inputs):
    data = _data(mia, mia_inputs)
    style = PaperStyle(width_pt=300, dpi=72, legend="inside", label_size=12)
    plot = mia.plot(
        data,
        style=style,
        csv="live/scrub_raw.csv",
        strategies=mia_inputs["strategies"],
        pii_types=PII,
    )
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


def test_live_inputs_are_parsed_once_until_they_change(mia_inputs):
    files = LiveFiles(mia_inputs["root"])
    parses = []
    path = mia_inputs["source"] / "scrub_raw.csv"
    for _ in range(2):
        files.read("live/scrub_raw.csv", lambda raw: parses.append(len(raw)) or len(raw))
    assert len(parses) == 1
    before = files.watch_stamp()
    time.sleep(0.01)
    path.write_text(path.read_text() + "\n")
    assert files.watch_stamp() != before
    files.read("live/scrub_raw.csv", lambda raw: parses.append(len(raw)) or len(raw))
    assert len(parses) == 2


def test_render_writes_png_and_pdf_and_nothing_else(mia_inputs):
    data = _data(mia, mia_inputs)
    name = "mia_joint_random_detection_relation"
    family = Family(mia_inputs["recipe"])
    assert family.output == paper.OUTPUT_ROOT / "panels"
    result = family.render(name, data, output=mia_inputs["output"])
    assert [Path(path).suffix for path in result["paths"]] == [".png", ".pdf"]
    assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    assert sorted(p.name for p in mia_inputs["output"].iterdir()) == [
        f"{name}.pdf",
        f"{name}.png",
    ]


def test_the_cli_renders_every_figure_previews_a_panel_and_lists_figures_first(mia_inputs, capsys, monkeypatch):
    monkeypatch.setattr(paper, "CONFIG_DIR", paper.CONFIG_DIR)  # --config moves it for the process
    _figures(mia_inputs["config"], {
        "teaser": {"panel": "mia_joint_detection_relation"},
        "row": {"panels": ["mia_joint_detection_relation", "mia_joint_random_detection_relation"]},
    })  # fmt: skip
    config, output = str(mia_inputs["config"]), mia_inputs["output"]
    run(parser().parse_args(["--config", config, "--output", str(output)]))
    rendered = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Only the figures, under their own names, each as PNG and PDF.
    assert [result["visual"] for result in rendered] == ["teaser", "row"]
    assert sorted(p.name for p in output.iterdir()) == ["row.pdf", "row.png", "teaser.pdf", "teaser.png"]
    run(parser().parse_args(["--config", config, "--output", str(output / "preview"),
                             "--visual", "mia_joint_random_detection_relation"]))  # fmt: skip
    assert [json.loads(line)["visual"] for line in capsys.readouterr().out.splitlines()] == [
        "mia_joint_random_detection_relation"]
    run(parser().parse_args(["--config", config, "--list-visuals"]))
    assert capsys.readouterr().out.split() == [
        "teaser", "row", "mia_joint_detection_relation", "mia_joint_random_detection_relation"]
    with pytest.raises(SystemExit):
        main(["--config", config, "--visual", "mystery_plot"])
    assert "Unknown visuals" in capsys.readouterr().err


def test_watch_rerenders_on_recipe_and_input_changes_and_survives_invalid_yaml(
    mia_inputs,
):
    log = mia_inputs["output"].parent / "watch.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "--visual", "mia_joint_detection_relation",
               "--config", str(mia_inputs["config"]), "--output", str(mia_inputs["output"]), "--watch"]  # fmt: skip
    image = mia_inputs["output"] / "mia_joint_detection_relation.png"
    with log.open("w") as stdout:
        process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT, cwd=paper.REPO)

        def wait_for(predicate):
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                assert process.poll() is None, log.read_text()
                if predicate():
                    return
                time.sleep(0.1)
            pytest.fail(log.read_text())

        def wait_for_rerender():
            old = image.stat().st_mtime_ns
            return lambda: image.stat().st_mtime_ns != old

        try:
            wait_for(image.exists)
            recipe = mia_inputs["recipe"].read_text()
            mia_inputs["recipe"].write_text("version: [")
            wait_for(lambda: "Preview unchanged:" in log.read_text())
            changed = wait_for_rerender()
            mia_inputs["recipe"].write_text(recipe)
            wait_for(changed)
            changed = wait_for_rerender()
            path = mia_inputs["source"] / "scrub_raw.csv"
            frame = pd.read_csv(path)
            frame["TPR@5%FPR"] += 7
            frame.to_csv(path, index=False)
            wait_for(changed)
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


# --- extraction inputs: ten targets per PII type, the same values in every run ------------

VALUES = {pii: [f"{pii}-{index}" for index in range(10)] for pii in (*PII, "name")}
BASELINE_HITS = {"email": 2, "phone_number": 4}
# (survivors, hits) per PII type; openpipe's phones survive past the values the
# unscrubbed run hands back, so that cell has no denominator at all.
RUNS = {
    "scenario0": {"email": (10, 2), "phone_number": (10, 4)},
    "openpipe": {"email": (5, 3), "phone_number": (5, 1)},
    "presidio": {"email": (4, 1), "phone_number": (8, 4)},
    "privasis_cleaner": {"email": (6, 3), "phone_number": (6, 3)},
    "anonymizer_4b_masked": {"email": (6, 1), "phone_number": (6, 2)},
}


def _extraction_rows(scrubber, plan, *, epoch, dataset="nemotron"):
    rows = []
    for pii, (survivors, hits) in plan.items():
        values = VALUES[pii][-survivors:] if (scrubber, pii) == ("openpipe", "phone_number") else VALUES[pii]
        for index, value in enumerate(values[:10]):
            survived = value in values[:survivors]
            rows.append(dict(scrubber=scrubber, dataset=dataset, pii_type=pii, pii=value, epoch=epoch,
                             pii_in_training=survived, normalized_extraction=survived and index < hits))  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture
def extraction_inputs(tmp_path):
    source = tmp_path / "extraction_source"
    source.mkdir()
    for scrubber, plan in RUNS.items():
        frame = pd.concat(
            [_extraction_rows(scrubber, plan, epoch=epoch) for epoch in (15, 20)],
            ignore_index=True,
        )
        frame = pd.concat(
            [frame, _extraction_rows(scrubber, {"name": (10, 9)}, epoch=20)],
            ignore_index=True,
        )
        frame.assign(decoding="nobracket").to_parquet(source / f"{scrubber}.parquet", index=False)
    _extraction_rows("openpipe", RUNS["openpipe"], epoch=20, dataset="privasis").to_parquet(
        source / "elsewhere.parquet", index=False
    )
    runs = [
        "live/scenario0.parquet",
        "live/openpipe.parquet",
        "live/presidio.parquet",
        "live/privasis_cleaner.parquet",
    ]
    family = _recipe(tmp_path, source, "extraction", "extraction", {
        "shared": {"pii_types": PII, "min_targets": 1,
                   "style": {"width_pt": 300, "dpi": 72, "yscale": "log", "legend": "inside"}},
        "visuals": {
            "extraction_joint_gain_relation": {"runs": runs},
            "extraction_methods_gain": {"kind": "method_gain", "runs": runs, "highlight": "presidio",
                                        "style": {"yscale": "linear", "legend": "right"}},
        },
    })  # fmt: skip
    return dict(**family, source=source, output=tmp_path / "out", runs=runs)


def _extraction_points(inputs, **options):
    options = {"runs": inputs["runs"], "pii_types": PII, "min_targets": 1, **options}
    return extraction.points(_data(extraction, inputs), **options)


def test_gain_divides_a_treatments_hits_by_the_unscrubbed_hits_on_the_same_values(
    extraction_inputs,
):
    frame = _extraction_points(extraction_inputs).set_index(["strategy", "pii_type"])
    # openpipe keeps five e-mails and hands back three; the unscrubbed run hands
    # back two of those same five, so its residue is 1.5x as extractable.
    assert frame.loc[("openpipe", "email"), "gain"] == pytest.approx(3 / BASELINE_HITS["email"])
    assert frame.loc[("openpipe", "email"), ["hits", "baseline_hits", "matched"]].tolist() == [3, 2, 5]
    assert frame.loc[("presidio", "phone_number"), "gain"] == pytest.approx(1.0)
    # A denominator of no hits leaves the ratio undefined, and a thin cell is not drawn.
    assert pd.isna(frame.loc[("openpipe", "phone_number"), "gain"])
    assert _extraction_points(extraction_inputs, min_targets=11).gain.isna().all()
    assert "scenario0" not in frame.index.get_level_values("strategy")
    assert set(frame.index.get_level_values("pii_type")) == set(PII)
    with pytest.raises(DataError, match="No records at epoch"):
        _extraction_points(extraction_inputs, epoch=7)


def test_a_rate_joins_by_the_corpus_the_dump_names_and_a_twin_reads_its_rewriters(
    extraction_inputs,
):
    frame = _extraction_points(
        extraction_inputs,
        runs=[*extraction_inputs["runs"], "live/anonymizer_4b_masked.parquet"],
    )
    rates = frame.set_index(["strategy", "pii_type"]).detection_pct
    assert rates[("openpipe", "phone_number")] == 69 and rates[("presidio", "email")] == 50
    # The producer's second spelling of the cleaner is one strategy with one rate.
    assert rates[("privasis", "email")] == 95 and "privasis_cleaner" not in rates.index.get_level_values(0)
    assert rates[("anonymizer_4b_masked", "email")] == 99
    with pytest.raises(DataError, match="span corpora"):
        _extraction_points(
            extraction_inputs,
            runs=[*extraction_inputs["runs"], "live/elsewhere.parquet"],
        )
    with pytest.raises(DataError, match="scenario0"):
        _extraction_points(extraction_inputs, runs=extraction_inputs["runs"][1:])


def test_reference_runs_share_the_denominator_and_the_layers_stay_apart(
    extraction_inputs,
):
    runs = extraction_inputs["runs"]
    alone = _extraction_points(extraction_inputs).set_index(["strategy", "pii_type"]).gain
    frame = _extraction_points(extraction_inputs, runs=runs[:2], reference_runs=runs[2:])
    assert set(frame[frame.layer.eq("reference")].strategy) == {"presidio", "privasis"}
    behind = frame[frame.layer.eq("reference")].set_index(["strategy", "pii_type"]).gain
    assert np.allclose(behind, alone.reindex(behind.index), equal_nan=True)
    with pytest.raises(DataError, match="both drawn and in the reference"):
        _extraction_points(extraction_inputs, runs=runs, reference_runs=runs[2:])
    with pytest.raises(DataError, match="Unavailable strategy"):
        _extraction_points(extraction_inputs, strategies=["piiranha"])
    plot = extraction.plot(_data(extraction, extraction_inputs),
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
    data = _data(extraction, extraction_inputs)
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
    data = _data(extraction, extraction_inputs)
    runs = extraction_inputs["runs"]
    frame = extraction.totals(data, runs=runs, pii_types=PII)
    points = _extraction_points(extraction_inputs, min_targets=0)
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


def test_extraction_renders_every_recipe_visual_as_png_and_pdf(extraction_inputs):
    data = _data(extraction, extraction_inputs)
    for name in yaml.safe_load(extraction_inputs["recipe"].read_text())["visuals"]:
        result = Family(extraction_inputs["recipe"]).render(name, data, output=extraction_inputs["output"])
        assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    names = sorted(p.name for p in extraction_inputs["output"].iterdir())
    assert names == sorted(f"{n}.{ext}" for n in ("extraction_joint_gain_relation", "extraction_methods_gain")
                           for ext in ("pdf", "png"))  # fmt: skip


# --- figures and the shipped recipes --------------------------------------------------------


def test_a_combined_row_draws_both_families_under_one_legend(mia_inputs, extraction_inputs, monkeypatch):
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["config"])
    panels = ["mia_joint_random_detection_relation", "extraction_joint_gain_relation"]
    plot = combined.plot(
        combined.Reader(),
        style=PaperStyle(width_pt=700, dpi=72, label_size=12),
        panels=panels,
    )
    assert len(plot.axes) == 2 and all(ax.get_legend() is None for ax in plot.axes)
    assert len(plot.figure.legends) == 1
    texts = [text.get_text() for text in plot.figure.legends[0].texts]
    assert texts == ["Email", "Phone Number", "Random Selection", "No scrubbing"]
    assert plot.figure.legends[0].texts[0].get_fontsize() == 12
    assert [ax.get_yscale() for ax in plot.axes] == ["linear", "log"]
    assert list(dict.fromkeys(plot.data.panel)) == panels
    plot.close()
    # One panel is drawn as it stands: its own size and its own legend, whatever the row style.
    alone = combined.plot(combined.Reader(), style=PaperStyle(width_pt=700, dpi=72), panel=panels[0])
    assert alone.figure.get_figwidth() == pytest.approx(300 / 72.27) and len(alone.figure.legends) == 1
    alone.close()
    for wrong in ({}, {"panel": panels[0], "panels": panels}):
        with pytest.raises(ValueError, match="one panel or a row"):
            combined.plot(combined.Reader(), **wrong)
    with pytest.raises(ValueError, match="Unknown panels"):
        combined.plot(combined.Reader(), panel="mystery_plot")


def test_a_shared_log_axis_labels_the_levels_of_the_shared_span(extraction_inputs, monkeypatch):
    recipe = yaml.safe_load(extraction_inputs["recipe"].read_text())
    recipe["visuals"]["extraction_openpipe_gain_relation"] = {"runs": extraction_inputs["runs"][:2]}
    extraction_inputs["recipe"].write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(paper, "CONFIG_DIR", extraction_inputs["config"])
    panels = ["extraction_joint_gain_relation", "extraction_openpipe_gain_relation"]
    own = [combined.plot(combined.Reader(), style=PaperStyle(width_pt=350, dpi=72), panels=[name])
           for name in panels]  # fmt: skip
    # The panels span different gains, so each alone labels other levels.
    assert list(own[0].axes[0].get_yticks()) != list(own[1].axes[0].get_yticks())
    for plot in own:
        plot.close()
    plot = combined.plot(combined.Reader(), style=PaperStyle(width_pt=700, dpi=72), panels=panels, sharey=True)
    first, second = plot.axes
    assert first.get_ylim() == second.get_ylim()
    assert list(first.get_yticks()) == list(second.get_yticks())
    assert all(low <= tick <= high for tick in first.get_yticks() for low, high in [first.get_ylim()])
    plot.close()


def test_an_attack_panel_draws_either_half_of_the_gain_itself(mia_inputs, monkeypatch):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", strategies=["openpipe", "privasis"], pii_types=PII)
    halves = {half: mia.attacks(data, half=half, **options).set_index(["strategy", "pii_type"])
              for half in ("unscrubbed", "scrubbed")}  # fmt: skip
    # The unscrubbed half is the gain's denominator, the scrubbed half its numerator, both pooled per draw.
    assert np.isclose(halves["unscrubbed"].loc[("openpipe", "phone_number"), "score"], 7.5)
    assert np.isclose(halves["scrubbed"].loc[("openpipe", "phone_number"), "score"], 14)
    # The unscrubbed arm is always drawn, the same attack in both halves, at no detection.
    for frame in halves.values():
        base = frame.loc[("scenario0", "email")]
        assert np.isclose(base.score, 14) and base.detection_pct == 0
    with pytest.raises(ValueError, match="half"):
        mia.attacks(data, half="both", **options)
    recipe = yaml.safe_load(mia_inputs["recipe"].read_text())
    recipe["visuals"].update({f"mia_{half}_fn_attack": {"kind": "attack", "half": half, **options}
                              for half in ("unscrubbed", "scrubbed")})  # fmt: skip
    mia_inputs["recipe"].write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["config"])
    plot = combined.plot(combined.Reader(), style=PaperStyle(width_pt=700, dpi=72),
                         panels=["mia_unscrubbed_fn_attack", "mia_scrubbed_fn_attack"], sharey=True)  # fmt: skip
    # One y scale for the two halves, the detection rate on x, and a shape per scrubber in the legend.
    assert plot.axes[0].get_ylim() == plot.axes[1].get_ylim()
    assert [ax.get_xlabel() for ax in plot.axes] == ["PII Detection Rate (%)"] * 2
    assert [ax.get_xscale() for ax in plot.axes] == ["log", "log"]
    assert [ax.get_ylabel() for ax in plot.axes] == ["MIA on Unscrubbed (%)", "MIA on Scrubbed (%)"]
    texts = [text.get_text() for text in plot.figure.legends[0].texts]
    assert texts == ["Email", "Phone Number", "OpenPipe Mask", "Privasis Cleaner", "No scrubbing (all PII)"]
    plot.close()


def test_a_method_gain_panel_draws_each_methods_gain_over_every_pii_type(mia_inputs, monkeypatch):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", pii_types=PII, strategies=["anonymizer_4b", "anonymizer_4b_masked", "privasis"])
    plot = mia.plot(data, kind="method_gain", highlight="anonymizer_4b", names="highlight",
                    arrow_from="anonymizer_4b_masked", style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    frame = plot.data.set_index("strategy")
    # A method's gain is that of totals; its rate the mean over the types it was attacked on.
    gains = mia.totals(data, **options).set_index("strategy").gain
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
    # In a row, the panels keep their titles and the methods sit in one legend beside it, the kinds in bold.
    recipe = yaml.safe_load(mia_inputs["recipe"].read_text())
    recipe["visuals"]["mia_methods_gain"] = {"kind": "method_gain", "highlight": "anonymizer_4b",
                                             "names": "highlight", **options}  # fmt: skip
    mia_inputs["recipe"].write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["config"])
    plot = combined.plot(combined.Reader(), style=PaperStyle(width_pt=700, dpi=72, legend="right"),
                         panels=["mia_methods_gain"] * 2, titles=["One", "Two"])  # fmt: skip
    assert [ax.get_title() for ax in plot.axes] == ["One", "Two"]
    assert all(ax.title.get_fontsize() == ax.xaxis.label.get_fontsize() for ax in plot.axes)
    (legend,) = plot.figure.legends
    assert legend._loc == "right" or legend.get_texts()[0].get_text() == "Masking"
    weights = {text.get_text(): text.get_fontweight() for text in legend.get_texts()}
    assert weights["Masking"] == weights["Rewriting"] == "bold" and weights["Privasis Cleaner"] == "normal"
    plot.close()
    with pytest.raises(ValueError, match="titles"):
        combined.plot(combined.Reader(), panels=["mia_methods_gain"], titles=["One", "Two"])
    with pytest.raises(DataError, match="presidio"):
        mia.plot(data, kind="method_gain", highlight="presidio", style=PaperStyle(dpi=72), **options)


def test_a_method_score_panel_draws_the_attack_on_the_missed_pii_against_the_unscrubbed_level(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", pii_types=PII, strategies=["anonymizer_4b", "openpipe", "privasis"])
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


def test_an_agreement_panel_pairs_each_cell_of_two_runs_around_the_diagonal(mia_inputs):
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
        "$y = x$", f"Pearson $r$ = {pearson:.2f}\nSpearman $\\rho$ = 1.00\n$n$ = 4"]
    assert f"{pearson:.2f}" != "1.00" and list(entries) == ["Email", "Phone Number"]
    plt.close(fig)
    # Its y is the reference run's, so a visual without one is refused.
    with pytest.raises(ValueError, match="reference_csv"):
        mia.plot(_data(mia, mia_inputs), kind="agreement", csv="live/scrub_raw.csv",
                 strategies=["anonymizer_4b"], pii_types=PII)  # fmt: skip


def test_shipped_recipes_draw_every_panel_into_a_figure_from_rated_strategies():
    corpora = yaml.safe_load((paper.CONFIG_DIR / "mia_detection.yaml").read_text())["rates"]
    index = paper.visual_index()  # every visual belongs to one family
    shipped = families()
    figures = shipped.pop("figures")
    assert figures.output == paper.OUTPUT_ROOT and figures.reader == "combined"
    used = []
    for name in figures.visuals():
        options, _ = figures.options(name)
        used += options.get("panels") or [options["panel"]]
    # Every panel is part of a figure: nothing is drawn that no figure includes.
    assert set(used) == set(index) - set(figures.visuals())
    for family in shipped.values():
        recipe = yaml.safe_load(family.recipe.read_text())
        assert family.output == paper.OUTPUT_ROOT / "panels" and family.module().plot
        assert recipe["data_root"].startswith("plot_data/")
        for name in family.visuals():
            options, _ = family.options(name)
            for strategy in options.get("strategies", []) if family.reader == "mia" else []:
                rated = strategy.removesuffix("_masked")
                assert any(all(rated in rates[pii] for pii in rates) for rates in corpora.values()), \
                    f"{name}: {strategy} has no rate"  # fmt: skip
            assert not set(options.get("runs", [])) & set(options.get("reference_runs", []))


@pytest.mark.skipif(
    not all((paper.REPO / "plot_data" / data).exists() for data in ("informia/nemotron_short_random",
                                                                    "informia/olmo_privasis", "mia/privasis_random",
                                                                    "extraction/nemotron", "benchmark")),
    reason="the live inputs are not linked on this machine",
)
def test_shipped_figures_render_from_the_live_inputs(tmp_path, capsys):
    run(parser().parse_args(["--output", str(tmp_path), "--dpi", "72"]))
    rendered = [json.loads(line)["visual"] for line in capsys.readouterr().out.splitlines()]
    assert rendered == families()["figures"].visuals()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{name}.{ext}" for name in rendered
                                                                for ext in ("pdf", "png"))  # fmt: skip
