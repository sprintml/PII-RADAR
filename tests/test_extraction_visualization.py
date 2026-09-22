"""Extraction records, gain calculations against the unscrubbed run, and paper exports."""

import json
from pathlib import Path

import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("pyarrow")

from src.edit_regen.visualization.data import REPO, DataError
from src.edit_regen.visualization.extraction import (
    PII_TYPES,
    PLOTS,
    ExtractionData,
    load_config as load_extraction_config,
    table_extraction_gain_relation,
)
from src.edit_regen.visualization.__main__ import parser
from src.edit_regen.visualization.paper import PaperStyle, render_one, run

PII = ("email", "phone_number")
# Ten targets per PII type, the same values in every run, so a gain pairs value
# for value; the unscrubbed run hands back the first two e-mails and the first
# four phones.
VALUES = {pii: [f"{pii}-{index}" for index in range(10)] for pii in (*PII, "name")}
BASELINE_HITS = {"email": 2, "phone_number": 4}
# (survivors, hits) per PII type. openpipe's phones survive past the values the
# unscrubbed run hands back, so that cell has no denominator at all.
RUNS = {
    "scenario0": {"email": (10, 2), "phone_number": (10, 4)},
    "openpipe": {"email": (5, 3), "phone_number": (5, 1)},
    "presidio": {"email": (4, 1), "phone_number": (8, 4)},
}


def _rows(scrubber, plan, *, epoch, dataset="privasis"):
    rows = []
    for pii, (survivors, hits) in plan.items():
        # openpipe keeps the tail of the phone list, everyone else the head.
        values = VALUES[pii][-survivors:] if (scrubber, pii) == ("openpipe", "phone_number") else VALUES[pii]
        for index, value in enumerate(values[:10]):
            survived = value in values[:survivors]
            rows.append(dict(scrubber=scrubber, dataset=dataset, pii_type=pii, pii=value, epoch=epoch,
                             pii_in_training=survived, normalized_extraction=survived and index < hits))
    return pd.DataFrame(rows)


@pytest.fixture
def extraction_inputs(tmp_path):
    source = tmp_path / "dump"
    source.mkdir()
    root = tmp_path / "plot_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    for scrubber, plan in RUNS.items():
        frame = pd.concat([_rows(scrubber, plan, epoch=epoch) for epoch in (15, 20)], ignore_index=True)
        # A name row the default selection must leave out, and a column the
        # reader is expected to ignore.
        frame = pd.concat([frame, _rows(scrubber, {"name": (10, 9)}, epoch=20)], ignore_index=True)
        frame.assign(decoding="nobracket").to_parquet(source / f"{scrubber}.parquet", index=False)
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({
        "version": 1,
        "rates": {pii: {"scenario0": 0.0, "openpipe": 0.7, "presidio": 1.0} for pii in (*PII, "name")},
    }))
    config = tmp_path / "catalog.yaml"
    config.write_text(yaml.safe_dump(dict(version=1, repository_root=str(tmp_path), data_root=str(root),
        output_root=str(tmp_path / "out"), detection_rates=str(detection))))
    runs = [f"live/{scrubber}.parquet" for scrubber in RUNS]
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "version": 1,
        "shared": {"formats": ["png"], "style": {"width_pt": 260, "dpi": 72, "yscale": "log",
                                                 "legend": "inside", "legend_columns": 1}},
        "visuals": {"extraction_gain_relation": {"runs": runs, "pii_types": list(PII), "min_targets": 1}},
    }))
    return dict(config=config, recipe=recipe, source=source, output=tmp_path / "out", runs=runs,
                detection=detection,
                options=dict(runs=runs, pii_types=list(PII), min_targets=1))


def _table(inputs, **options):
    data = ExtractionData(load_extraction_config(inputs["config"]))
    return table_extraction_gain_relation(data, **{**inputs["options"], **options})


def _points(inputs, **options):
    return _table(inputs, **options).data


def test_default_extraction_catalog_uses_shared_plot_data_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_extraction_config()["data_root"] == REPO / "plot_data" / "extraction"


def test_gain_divides_a_treatments_hits_by_the_unscrubbed_hits_on_the_same_values(extraction_inputs):
    frame = _points(extraction_inputs).set_index(["strategy", "pii_type"])
    # openpipe keeps five e-mails and hands back three; the unscrubbed run hands
    # back two of those same five, so its residue is 1.5x as extractable.
    assert frame.loc[("openpipe", "email"), "gain"] == pytest.approx(3 / BASELINE_HITS["email"])
    assert frame.loc[("presidio", "phone_number"), "gain"] == pytest.approx(4 / BASELINE_HITS["phone_number"])
    assert frame.loc[("openpipe", "email"), ["hits", "baseline_hits", "matched"]].tolist() == [3, 2, 5]
    # The denominator is every gain's, so it is never a drawn strategy of its own.
    assert "scenario0" not in set(frame.index.get_level_values("strategy"))


def test_a_cell_whose_unscrubbed_side_hands_back_nothing_has_no_gain(extraction_inputs):
    frame = _points(extraction_inputs).set_index(["strategy", "pii_type"])
    row = frame.loc[("openpipe", "phone_number")]
    assert row.baseline_hits == 0 and row.hits == 1 and pd.isna(row.gain)


def test_a_thin_denominator_is_dropped_when_the_recipe_asks(extraction_inputs):
    frame = _points(extraction_inputs, min_baseline_hits=3).set_index(["strategy", "pii_type"])
    assert pd.isna(frame.loc[("openpipe", "email"), "gain"])  # two unscrubbed hits, below the bar
    assert frame.loc[("presidio", "phone_number"), "gain"] == pytest.approx(1.0)


def test_names_stay_out_of_the_default_selection(extraction_inputs):
    assert "name" not in PII_TYPES
    assert set(_points(extraction_inputs).pii_type) == set(PII)
    # The records carry names; only a recipe that asks for them draws them.
    assert set(_points(extraction_inputs, pii_types=["name"]).pii_type) == {"name"}


def test_one_epoch_at_a_time_and_an_absent_one_is_refused(extraction_inputs):
    # Ten targets per drawn cell, except openpipe's phones, whose run carries
    # only the five values it left standing; the unscrubbed run is the
    # denominator of every gain, not a row of its own.
    assert _points(extraction_inputs, epoch=15).prompted.sum() == 35
    with pytest.raises(DataError, match="No records at epoch 5"):
        _table(extraction_inputs, epoch=5)


def test_runs_without_an_unscrubbed_arm_or_spanning_corpora_are_refused(extraction_inputs):
    with pytest.raises(DataError, match="every gain's denominator"):
        _table(extraction_inputs, runs=[run for run in extraction_inputs["runs"] if "scenario0" not in run])
    other = extraction_inputs["source"] / "world.parquet"
    pd.concat([_rows("anonymizer_4b", RUNS["openpipe"], epoch=20, dataset="mw")]).to_parquet(other, index=False)
    with pytest.raises(DataError, match="span corpora"):
        _table(extraction_inputs, runs=[*extraction_inputs["runs"], "live/world.parquet"])


def test_the_panel_holds_the_legend_inside_and_labels_its_log_levels(extraction_inputs):
    data = ExtractionData(load_extraction_config(extraction_inputs["config"]))
    style = PaperStyle(width_pt=260, dpi=72, yscale="log", legend="inside", legend_columns=1)
    plot = PLOTS["extraction_gain_relation"](data, style=style, **extraction_inputs["options"])
    try:
        ax = plot.axes.flat[0]
        assert ax.get_yscale() == "log" and ax.get_xlabel() == "PII Detection Rate (%)"
        assert ax.get_ylabel() == "Extraction Gain"
        assert ax.get_legend() is not None and plot.figure.legends == []
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        # The level the series are read against is named last, after them.
        assert labels[-1] == "No scrubbing" and ax.get_legend().get_title().get_text() == "PII Type:"
        assert "1.5" in [tick.get_text() for tick in ax.get_yticklabels()]
    finally:
        plot.close()


def test_extraction_figure_and_table_export_from_live_inputs(extraction_inputs, capsys):
    data = ExtractionData(load_extraction_config(extraction_inputs["config"]))
    result = render_one("extraction_gain_relation", data, extraction_inputs["recipe"],
                        output=extraction_inputs["output"], kind="both", formats=["png", "pdf"])
    assert [Path(path).suffix for path in result["paths"]][:2] == [".png", ".pdf"]
    for path in result["paths"]:
        assert Path(path).stat().st_size > 100
    provenance = json.loads((extraction_inputs["output"] / "extraction_gain_relation.plot.json").read_text())
    # Every run the recipe named, plus the detection file the x axis comes from.
    assert set(provenance["selected_input_sha256"]) == {*extraction_inputs["runs"],
                                                        str(extraction_inputs["detection"])}
    assert provenance["code_sha256"].keys() == {"paper.py", "extraction.py", "style.py"}


def test_one_family_renders_whole_while_the_other_stays_untouched(extraction_inputs, capsys):
    args = parser().parse_args(["paper", "--family", "extraction", "--config", str(extraction_inputs["config"]),
                                "--recipe", str(extraction_inputs["recipe"]),
                                "--output", str(extraction_inputs["output"]), "--formats", "png"])
    run(args)
    rendered = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [result["visual"] for result in rendered] == list(PLOTS)
