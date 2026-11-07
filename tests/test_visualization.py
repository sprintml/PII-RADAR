"""The paper visuals: gain calculations, detection-rate joins, drawing, rendering and the watch loop."""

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

from src.edit_regen.visualization import combined, extraction, mia, panels, paper
from src.edit_regen.visualization.__main__ import main, parser, run
from src.edit_regen.visualization.data import DataError, LiveFiles, parse_detection_rates
from src.edit_regen.visualization.paper import Family, families, family_of
from src.edit_regen.visualization.style import REFERENCE_COLOR, PaperStyle

PII = ["email", "phone_number"]
RATES = {
    "nemotron": {pii: {"scenario0": 0.0, "openpipe": rate, "privasis": 0.95, "anonymizer_4b": 1.0, "presidio": 0.5}
                 for pii, rate in zip(PII, (0.96, 0.69))},
    "privasis": {pii: {"scenario0": 0.0, "openpipe": 0.33, "presidio": 0.8} for pii in PII},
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
    """A family ``name`` read by ``reader`` from ``source``, linked as ``live``, in the test's recipe directory."""
    root = tmp_path / f"{name}_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({"version": 1, "rates": RATES}))
    path = tmp_path / "recipes" / f"{name}_paper.yaml"
    path.parent.mkdir(exist_ok=True)
    header = dict(version=1, reader=reader, data_root=str(root), detection_rates=str(detection))
    path.write_text(yaml.safe_dump({**header, **recipe}))
    return dict(root=root, detection=detection, recipe=path)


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
    # The older corpus spells the transfer CSV with the bare strategy.
    _write_run(source, "privasis", _mia_rows(["privasis_scenario0", "privasis_openpipe"]),
               baseline="privasis_scenario0", spelling="scenario0")  # fmt: skip
    drawn = ["openpipe", "privasis", "anonymizer_4b"]
    family = _recipe(tmp_path, source, "mia", "mia", {
        "shared": {"formats": ["png"], "pii_types": PII, "style": {"width_pt": 300, "dpi": 72}},
        "visuals": {
            "mia_joint_detection_relation": {"csv": "live/scrub_raw.csv", "strategies": drawn},
            "mia_joint_random_detection_relation": {
                "csv": "live/scrub_raw.csv", "reference_csv": "live/random_raw.csv", "strategies": drawn,
                "style": {"labels": {"reference": "Random Selection"}}},
            "mia_masked_rewrite_detection_relation": {
                "csv": "live/scrub_raw.csv", "reference_csv": "live/scrub_raw.csv",
                "strategies": ["anonymizer_4b"], "reference_strategies": ["anonymizer_4b_masked"],
                "style": {"color_by": "layer", "labels": {"treatment": "Rewrite", "reference": "Mask"}}},
        },
    })  # fmt: skip
    return dict(**family, source=source, output=tmp_path / "out", strategies=drawn)


def _mia_points(inputs, **options):
    return mia.points(_data(mia, inputs), pii_types=PII, **options)


@pytest.mark.parametrize("model,expected", [
    ("nemotron_scenario0", ("nemotron", "scenario0")),
    ("olmo_nemotron_privacy_filter", ("nemotron", "privacy_filter")),
    ("nemotron_random_openpipe", ("nemotron", "openpipe")),
    ("privasis_rewritten_random_anonymizer_4b", ("privasis", "anonymizer_4b")),
    ("nemotron_privasis_cleaner_masked", ("nemotron", "privasis_masked")),
    ("nemotron_gpt_privasis_cleaner_4b", ("nemotron_gpt", "privasis_cleaner_4b")),
    ("nemotron_qwen_scenario0", ("nemotron_qwen", "scenario0")),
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


def test_an_option_goes_to_the_function_that_takes_it_and_a_typo_is_refused(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", strategies=["anonymizer_4b", "privasis"], pii_types=PII)
    # A shared option only another kind takes is left out: a per-method panel has no error bars.
    plot = mia.plot(data, kind="exposure", highlight="anonymizer_4b", error_scale=1.96,
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    assert set(plot.data.strategy) == {"scenario0", "anonymizer_4b", "privasis"}
    plot.close()
    for typo in ({"error_scal": 1.96}, {"higlight": "privasis"}):
        with pytest.raises(ValueError, match="No kind takes"):
            mia.plot(data, **options, **typo)
    with pytest.raises(ValueError, match="kind must be one of"):
        mia.plot(data, kind="pie", **options)


def test_bars_divide_the_attack_averaged_over_pii_types_and_pair_the_layers(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", reference_csv="live/scrub_raw.csv", strategies=["anonymizer_4b"],
                   reference_strategies=["anonymizer_4b_masked"], pii_types=PII)  # fmt: skip
    frame = mia.totals(data, **options).set_index("strategy")
    # Each draw averages both halves over the PII types, then divides.
    assert np.isclose(frame.loc["anonymizer_4b", "gain"], np.mean([(13 + d) / (6.5 + d) for d in range(3)]))
    assert frame.loc["anonymizer_4b_masked", "layer"] == "reference"
    plot = mia.plot(data, kind="bars", style=PaperStyle(labels={"treatment": "Rewrite", "reference": "Mask"}),
                    **options)  # fmt: skip
    assert list(plot.legend) == ["Mask", "Rewrite", "No scrubbing"]
    assert [tick.get_text() for tick in plot.axes[0].get_xticklabels()] == ["Anonymizer 4B"]
    # The bars are also a table: the reference column first, the spread left out.
    (path,) = plot.save(mia_inputs["output"] / "bars", formats=["tex"])
    tex = path.read_text()
    assert r"\multicolumn{2}{c}{MIA Leakage Gain}" in tex and "Scrubber & Mask & Rewrite" in tex
    assert f"Anonymizer 4B & ${plot.data.gain.iloc[1]:.2f}$" in tex and r"\pm" not in tex
    # Only the Rewrite column carries a direction against Mask.
    assert sum(tex.count(arrow) for arrow in panels.ARROWS.values()) == 1
    plot.close()
    relation = mia.plot(data, csv="live/scrub_raw.csv", strategies=["anonymizer_4b"], pii_types=PII)
    with pytest.raises(ValueError, match="Only bar figures"):
        relation.save(mia_inputs["output"] / "relation", formats=["tex"])
    relation.close()
    # An average over fewer types is another quantity: openpipe was never attacked on e-mail.
    with pytest.raises(DataError, match="lack a selected PII type"):
        mia.totals(data, csv="live/scrub_raw.csv", strategies=["openpipe"], pii_types=PII)


def test_a_rate_belongs_to_the_corpus_the_models_trained_on(mia_inputs):
    data = _data(mia, mia_inputs)
    assert data.transfer_csv("live/privasis_raw.csv", metric="AUC") == "live/privasis_scenario0_fn_raw.csv"
    assert data.transfer_csv("live/scrub_raw.csv", metric="AUC") == "live/scrub_nemotron_scenario0_fn_raw.csv"
    older = mia.points(data, csv="live/privasis_raw.csv", strategies=["openpipe"], pii_types=PII)
    assert older.detection_pct.eq(33).all() and older.corpus.eq("privasis").all()
    with pytest.raises(DataError, match="keyed by corpus"):
        parse_detection_rates(yaml.safe_dump({"version": 1, "rates": {"elsewhere": {}}}).encode())


def test_a_reference_layer_is_drawn_behind_in_grey_or_coloured_by_layer(mia_inputs):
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
    style = PaperStyle(
        width_pt=300,
        dpi=72,
        color_by="layer",
        labels={"treatment": "Rewrite", "reference": "Mask"},
    )
    plot = mia.plot(data, style=style, **options)
    assert list(plot.legend) == [
        "Rewrite",
        "Mask",
        "Email",
        "Phone Number",
        "No scrubbing",
    ]
    assert plot.legend["Rewrite"].get_facecolor() != plot.legend["Mask"].get_facecolor()
    assert not any(line.get_markeredgecolor() == REFERENCE_COLOR for line in plot.axes[0].lines)
    plot.close()
    with pytest.raises(ValueError, match="reference_strategies"):
        mia.points(
            data,
            csv="live/scrub_raw.csv",
            strategies=["openpipe"],
            reference_strategies=["openpipe"],
        )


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
    result = family.render(name, data, output=mia_inputs["output"], formats=["png", "pdf"])
    assert [Path(path).suffix for path in result["paths"]] == [".png", ".pdf"]
    assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    assert sorted(p.name for p in mia_inputs["output"].iterdir()) == [
        f"{name}.pdf",
        f"{name}.png",
    ]
    with pytest.raises(ValueError, match="formats must select png, pdf and/or tex"):
        family.render(name, data, output=mia_inputs["output"], formats=["svg"])
    with pytest.raises(ValueError, match="Unknown visual"):
        family_of("mystery_plot")


def test_the_cli_renders_a_family_whole_and_lists_every_visual(mia_inputs, capsys):
    args = parser().parse_args(["--recipe", str(mia_inputs["recipe"]), "--output", str(mia_inputs["output"]),
                                "--formats", "png"])  # fmt: skip
    run(args)
    rendered = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    expected = list(yaml.safe_load(mia_inputs["recipe"].read_text())["visuals"])
    assert [result["visual"] for result in rendered] == expected
    assert all(Path(result["paths"][0]).stat().st_size > 100 for result in rendered)
    run(parser().parse_args(["--list-visuals"]))
    assert capsys.readouterr().out.split() == list(paper.visual_index())
    # A data directory belongs to one family, so it cannot stand in for every family's inputs.
    with pytest.raises(SystemExit):
        main(["--data-root", str(mia_inputs["root"])])
    assert "one family" in capsys.readouterr().err


def test_watch_rerenders_on_recipe_and_input_changes_and_survives_invalid_yaml(
    mia_inputs,
):
    log = mia_inputs["output"].parent / "watch.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "--visual", "mia_joint_detection_relation",
               "--recipe", str(mia_inputs["recipe"]), "--output", str(mia_inputs["output"]), "--watch"]  # fmt: skip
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
        "shared": {"formats": ["png"], "pii_types": PII, "min_targets": 1,
                   "style": {"width_pt": 300, "dpi": 72, "yscale": "log", "legend": "inside"}},
        "visuals": {
            "extraction_joint_gain_relation": {"runs": runs},
            "extraction_masked_rewrite_gain_relation": {
                "runs": runs[:2], "reference_runs": ["live/anonymizer_4b_masked.parquet"],
                "style": {"color_by": "layer", "labels": {"treatment": "Rewrite", "reference": "Mask"}}},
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


def test_extraction_bars_average_the_rates_over_pii_types_before_dividing(extraction_inputs):
    data = _data(extraction, extraction_inputs)
    runs = extraction_inputs["runs"]
    frame = extraction.totals(data, runs=runs[:2], reference_runs=["live/anonymizer_4b_masked.parquet"], pii_types=PII)
    points = _extraction_points(extraction_inputs, runs=runs[:2], reference_runs=["live/anonymizer_4b_masked.parquet"])
    assert list(frame.layer) == ["treatment", "reference"] and "scenario0" not in set(frame.strategy)
    for strategy, row in frame.set_index("strategy").iterrows():
        cells = points[points.strategy.eq(strategy)]
        own = (cells.hits / cells.matched).mean()
        assert np.isclose(row.gain, own / (cells.baseline_hits / cells.matched).mean())
    plot = extraction.plot(data, kind="bars", style=PaperStyle(), runs=runs[:2],
                           reference_runs=["live/anonymizer_4b_masked.parquet"], pii_types=PII)  # fmt: skip
    assert len(plot.axes[0].patches) == 2
    plot.close()


def test_extraction_renders_every_recipe_visual_as_png_and_pdf(extraction_inputs):
    data = _data(extraction, extraction_inputs)
    for name in yaml.safe_load(extraction_inputs["recipe"].read_text())["visuals"]:
        result = Family(extraction_inputs["recipe"]).render(name, data, output=extraction_inputs["output"],
                                                            formats=["png", "pdf"])  # fmt: skip
        assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    names = sorted(p.name for p in extraction_inputs["output"].iterdir())
    assert names == sorted(f"{n}.{ext}" for n in ("extraction_joint_gain_relation",
                                                  "extraction_masked_rewrite_gain_relation") for ext in ("pdf", "png"))  # fmt: skip


# --- combined and the shipped recipes -------------------------------------------------------


def test_a_combined_row_draws_both_families_under_one_legend(mia_inputs, extraction_inputs, monkeypatch):
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["recipe"].parent)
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


def test_a_shared_log_axis_labels_the_levels_of_the_shared_span(extraction_inputs, monkeypatch):
    recipe = yaml.safe_load(extraction_inputs["recipe"].read_text())
    recipe["visuals"]["extraction_openpipe_gain_relation"] = {"runs": extraction_inputs["runs"][:2]}
    extraction_inputs["recipe"].write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(paper, "CONFIG_DIR", extraction_inputs["recipe"].parent)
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
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["recipe"].parent)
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


def test_an_exposure_panel_reaches_the_survivors_the_attack_hits_one_point_per_method(mia_inputs):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", pii_types=PII,
                   strategies=["anonymizer_4b", "anonymizer_4b_masked", "openpipe", "privasis"])  # fmt: skip
    plot = mia.plot(data, kind="exposure", highlight="anonymizer_4b", detection_from=60,
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    frame = plot.data.set_index("strategy")
    # Every scrubbed attack pools to 14%; a type's exposure is the share of its values missed, then hit.
    # openpipe was never attacked on e-mail, so its phones alone (69% detected) are its exposure.
    # The unscrubbed arm misses everything, so its exposure is its whole attack: the level drawn as a line.
    assert frame.exposure_pct.to_dict() == pytest.approx(
        {"scenario0": 14, "anonymizer_4b": 0.14, "anonymizer_4b_masked": 0.14, "openpipe": 4.34, "privasis": 0.7})
    assert frame.pii_types.to_dict() == {"scenario0": 2, "anonymizer_4b": 2, "anonymizer_4b_masked": 2,
                                         "openpipe": 1, "privasis": 2}  # fmt: skip
    (ax,) = plot.axes
    assert ax.get_yscale() == "function" and ax.get_xlim() == (60, 100.5)
    assert ax.get_ylabel() == "PII Exposed to MIA (%)"
    # The highlight is a star; the masked twin masks, as openpipe does; privasis rewrites.
    markers = [line.get_marker() for line in ax.lines if line.get_marker() not in ("None", None, "")]
    assert sorted(markers) == ["*", "D", "o", "o"]
    assert plot.legend == {}  # every method is named beside its point
    assert len(ax.texts) == 5 and ax.texts[-1].get_text() == "No scrubbing"
    # 14% is above the methods' 11%, so it sits past a break: 1 to 11 keeps its decade, 11 to 14 is squeezed.
    scale = ax.yaxis.get_transform()
    heights = scale.transform([1.0, 11.0, 14.0])
    assert heights[1] - heights[0] == pytest.approx(np.log10(11)) and 0 < heights[2] - heights[1] < 0.35
    assert 14 in ax.get_yticks() and ax.get_ylim()[1] > 14
    plot.close()
    plot = mia.plot(data, kind="exposure", highlight="anonymizer_4b", names="highlight",
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    assert [text.get_text() for text in plot.axes[0].texts] == ["Anonymizer 4B", "No scrubbing"]
    # The methods named nowhere else are in the legend under their kind, each in its tool's colour.
    assert list(plot.legend) == ["Masking", "anonymizer_4b_masked", "OpenPipe Mask", " ", "  ", "Rewriting", "Privasis Cleaner"]
    assert plot.legend["OpenPipe Mask"].get_markerfacecolor() == "#0072B2"
    plot.close()
    plot = mia.plot(data, kind="exposure", highlight="anonymizer_4b", names=["openpipe"],
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    assert sorted(text.get_text() for text in plot.axes[0].texts) == ["Anonymizer 4B", "No scrubbing", "OpenPipe Mask"]
    assert "OpenPipe Mask" not in plot.legend
    plot.close()
    # Without the highlight and the twin, privasis (95% detected, 0.7%) beats openpipe on both axes, so the
    # frontier is one corner at privasis, from the left edge out and up to the unscrubbed 14%.
    plot = mia.plot(data, kind="exposure", highlight="anonymizer_4b", frontier_without=["anonymizer_4b_masked"],
                    style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    ax = plot.axes[0]
    (line,) = [line for line in ax.lines if line.get_linestyle() == "--" and len(line.get_xdata()) > 2]
    assert list(line.get_xdata()) == [70, 95, 95] and list(line.get_ydata()) == pytest.approx([0.7, 0.7, 14])
    assert "Prior-work frontier" in [text.get_text() for text in ax.texts]
    plot.close()
    with pytest.raises(DataError, match="presidio"):
        mia.plot(data, kind="exposure", highlight="presidio", style=PaperStyle(dpi=72), **options)


def test_a_method_gain_panel_draws_each_methods_gain_over_every_pii_type(mia_inputs, monkeypatch):
    data = _data(mia, mia_inputs)
    options = dict(csv="live/scrub_raw.csv", pii_types=PII, strategies=["anonymizer_4b", "anonymizer_4b_masked", "privasis"])
    plot = mia.plot(data, kind="method_gain", highlight="anonymizer_4b", names="highlight",
                    arrow_from="anonymizer_4b_masked", style=PaperStyle(dpi=72, legend=False), **options)  # fmt: skip
    frame = plot.data.set_index("strategy")
    # A method's gain is that of totals; its rate the mean over the types, as on the exposure panel.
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
    monkeypatch.setattr(paper, "CONFIG_DIR", mia_inputs["recipe"].parent)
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


def test_shipped_recipes_name_their_family_and_only_rated_strategies():
    rates = yaml.safe_load((paper.CONFIG_DIR / "mia_detection.yaml").read_text())["rates"]["nemotron"]
    index = paper.visual_index()  # every visual belongs to one family
    shipped = families()
    assert list(shipped)[-1] == "combined" and {family.reader for family in shipped.values()} == {
        "mia", "extraction", "combined"}  # fmt: skip
    for family in shipped.values():
        recipe = yaml.safe_load(family.recipe.read_text())
        assert family.output == paper.OUTPUT_ROOT / family.name and family.module().plot
        assert family.reader == "combined" or recipe["data_root"].startswith("plot_data/")
        for name, visual in recipe["visuals"].items():
            assert name.startswith(family.name + "_") and family_of(name) == family
            for key in ("strategies", "reference_strategies"):
                for strategy in visual.get(key, []) if family.reader == "mia" else []:
                    rated = strategy.removesuffix("_masked")
                    assert all(rated in rates[pii] for pii in rates), f"{name}: {strategy} has no rate"
            for panel in visual.get("panels", []):
                assert panel in index
            assert not set(visual.get("runs", [])) & set(visual.get("reference_runs", []))


@pytest.mark.skipif(
    not (paper.REPO / "plot_data/informia/nemotron_short_random").exists()
    or not (paper.REPO / "plot_data/extraction/nemotron").exists(),
    reason="the live inputs are not linked on this machine",
)
def test_shipped_visuals_render_from_the_live_inputs(tmp_path, capsys):
    run(parser().parse_args(["--output", str(tmp_path), "--formats", "png", "--dpi", "72"]))
    rendered = [json.loads(line)["visual"] for line in capsys.readouterr().out.splitlines()]
    assert rendered == list(paper.visual_index())
    assert sorted(p.stem for p in tmp_path.glob("*.png")) == sorted(rendered)
