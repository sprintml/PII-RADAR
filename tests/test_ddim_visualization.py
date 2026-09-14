"""Live DDIM runs: catalog resolution, artifact checks, N/A semantics, restarts and exports."""

import json

import numpy as np
import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from src.edit_regen.visualization.data import DataError, sha256
from src.edit_regen.visualization.paper import family_of, list_visuals, render_one
from src.edit_regen.visualization.paper_ddim import (
    ALIASES,
    PLOTS,
    TABLES,
    DDIMData,
    plot_ddim_curves,
    plot_ddim_fields,
    plot_ddim_monitor_format,
    table_ddim_curves,
    table_ddim_dependencies,
    table_ddim_fields,
    table_ddim_monitor_format,
    table_ddim_summary,
)

SHA = "a" * 64
VALIDITY_FLAGS = (
    "decode_valid", "eos_present", "eos_terminal", "eos_valid", "syntax_valid", "allowed_keys", "ordered_keys",
    "unique_keys", "duplicate_keys", "nonempty_values", "empty_values", "trailing_separator", "schema_valid",
    "reference_schema_valid", "parse_valid", "strict_generation_valid", "reference_strict_generation_valid",
    "text_round_trip", "token_round_trip", "complete_schema",
)  # fmt: skip


def _field(kind, presence, **distribution):
    record = {
        "type": kind,
        "presence": presence,
        "presence_rate": presence / 100,
        "format_valid_rate": 0.9,
        "range_valid_rate": 0.8,
        "unique_values": 7,
        "uniqueness_rate": 0.07,
        "entropy_nats": 1.5,
        "largest_mode_frequency": 0.2,
    }
    record[f"{kind}_distribution"] = distribution
    return record


def _evaluation(sha=SHA):
    distance = {"total_variation": 0.4, "jensen_shannon_nats": 0.1, "unseen_mass": 0.05}
    pair = {
        "count": 90,
        "coverage_rate": 0.9,
        "mutual_information_nats": 0.6,
        "normalized_mutual_information": 0.44,
        "joint_distance": {"total_variation": 0.47, "jensen_shannon_nats": 0.23, "unseen_mass": 0.43},
        "reference": {"count": 100, "mutual_information_nats": 1.8, "normalized_mutual_information": 0.61},
    }
    return {
        "evaluator": "vae_profile_ddim",
        "checkpoint_sha256": sha,
        "protocol": {"samples": 100, "seed": 1, "sampling_steps": 50},
        "representations": {
            "samples": 100,
            "sliced_wasserstein_128": 0.02,
            "normalized_mean_drift": 0.019,
            "diagonal_std_error": 0.1,
            "generated_coordinate_mean": 0.008,
            "reference_coordinate_mean": 0.0084,
            "generated_coordinate_std": 0.318,
            "reference_coordinate_std": 0.288,
        },
        "generation": {
            "version": 3,
            "profiles": 100,
            "validity": {flag: {"count": 10 * i, "rate": 0.1 * i} for i, flag in enumerate(VALIDITY_FLAGS)},
            "diversity": {"uniqueness_rate": 1.0, "largest_mode_frequency": 0.01},
            "fields": {
                "blood_type": _field(
                    "categorical", 100, support=8, effective_support=6.5, reference_support=9, **distance
                ),
                "age": _field(
                    "numeric",
                    100,
                    mean=50.0,
                    std=20.0,
                    standardized_mean_difference=-0.03,
                    std_ratio=1.07,
                    exact_value_distance=distance,
                    reference={"mean": 51.0, "std": 19.0},
                ),
                "email": _field(
                    "string",
                    95,
                    exact_value_distance={"total_variation": 1.0, "jensen_shannon_nats": 0.69, "unseen_mass": 1.0},
                    shape_distance={"total_variation": 0.06, "jensen_shannon_nats": 0.01, "unseen_mass": 0.02},
                    length={"mean": 25.4, "std": 5.0},
                    reference_length={"mean": 25.9, "std": 3.0},
                ),
            },
            "schema": {
                "generated_key_presence_rates": {"blood_type": 1.0, "age": 1.0, "email": 0.95},
                "reference_key_presence_rates": {"blood_type": 1.0, "age": 1.0},  # email absent on purpose
                "signature_support": 12,
                "reference_signature_support": 2,
                "signature_distance": {"total_variation": 0.7, "jensen_shannon_nats": 0.35, "unseen_mass": 0.7},
                "maximum_key_presence_absolute_difference": 0.23,
            },
            "dependencies": {"age|blood_type": pair, "blood_type|email": {**pair, "count": 80}},
            "collisions": {"evaluated": 0, "any_identifier_match_rate": 0.0, "near_collision_rate": 0.0},
        },
        "conditioning_adherence": {
            "profiles": 100,
            "exact_ordered_layout_match_rate": 0.28,
            "field_set_match_rate": 0.3,
        },
    }


def _history(steps, *, monitor, restart_from=None):
    def train(step, offset=0.0):
        return {
            "step": step,
            "epoch": step / 40,
            "loss": 1 / step + offset,
            "ddim/diffusion_loss": 1 / step + offset,
            "ddim/snr_low_loss": 0.5 / step,
            "learning_rate": 0.0 if step == 1 else 1e-4,
        }

    rows = []
    for step in steps:
        rows.append(train(step))
        if step % 10 == 0:
            rows.append({"step": step, "epoch": step / 40, "eval_ddim_loss": 1 / step, "eval_samples": 8})
        if monitor and step % 20 == 0:
            rows.append(
                {
                    "step": step,
                    "epoch": step / 40,
                    "ddim_monitor/parse_valid_rate": step / 100,
                    "ddim_monitor/format/values": 30.0,
                    "ddim_monitor/format/template_rate": 0.8,
                    "ddim_monitor/format/semantic_checked": 10.0,
                    "ddim_monitor/format/semantic_rate": 0.9,
                    "ddim_monitor/format/email/values": 10.0,
                    "ddim_monitor/format/email/template_rate": 0.7,
                    "ddim_monitor/format/email/relaxed_template_rate": 0.75,
                    "ddim_monitor/format/email/region_template_rate": 0.6,
                    "ddim_monitor/format/email/semantic_checked": 10.0,
                    "ddim_monitor/format/email/semantic_rate": 0.95,
                }
            )
    if restart_from is not None:
        # A resumed run appends a second segment whose steps overlap the first.
        rows += [train(step, offset=10.0) for step in range(restart_from, steps[-1] + 1)]
    return "".join(json.dumps(row) + "\n" for row in rows)


@pytest.fixture
def ddim_inputs(tmp_path):
    root = tmp_path / "plot_data"
    for directory in ("outputs/a", "outputs/b", "evaluation/a", "evaluation/b"):
        (root / directory).mkdir(parents=True)
    (root / "outputs/a/history.jsonl").write_text(_history(range(1, 41), monitor=True, restart_from=31))
    (root / "outputs/b/history.jsonl").write_text(_history(range(1, 31), monitor=False))
    (root / "outputs/a/summary.json").write_text(json.dumps({"final_checkpoint_sha256": SHA}))
    (root / "evaluation/a/metrics.json").write_text(json.dumps(_evaluation()))
    catalog = tmp_path / "ddim.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "repository_root": str(tmp_path),
                "data_root": "plot_data",
                "output_root": "plots_out",
                "runs": {
                    "a": {
                        "label": "Run A",
                        "history": "outputs/a/history.jsonl",
                        "summary": "outputs/a/summary.json",
                        "evaluation": "evaluation/a/metrics.json",
                    },
                    # Configured but not yet written: joins the evaluation visuals once it exists.
                    "b": {"label": "Run B", "history": "outputs/b/history.jsonl", "evaluation": "evaluation/b/metrics.json"},
                },
            }
        )
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "shared": {"runs": "all", "formats": ["png"], "style": {"dpi": 72, "width_pt": 480}},
                "visuals": {
                    "ddim_summary": {},
                    "ddim_validity": {"metrics": ["parse_valid", "schema_valid", "exact_layout"], "percent": True},
                    "ddim_fields": {},
                    "ddim_field_distributions": {"metrics": ["tv", "shape_tv", "smd", "length"]},
                    "ddim_dependencies": {},
                    "ddim_curves": {"metrics": ["ddim/diffusion_loss", "learning_rate"], "smooth": 3, "logy": ["learning_rate"]},
                    "ddim_validation_curves": {"metrics": ["eval_ddim_loss"]},
                    "ddim_monitor_curves": {"metrics": ["ddim_monitor/parse_valid_rate"], "percent": True},
                    "ddim_monitor_format": {},
                },
            }
        )
    )
    return DDIMData(catalog), catalog, recipe


def test_family_routing_and_listing():
    assert family_of("ddim_fields").name == "ddim"
    assert family_of("mia_rewrite_detection_relation").name == "mia" and family_of("global_format").name == "vae"
    assert {*PLOTS} <= set(list_visuals()) and set(ALIASES) <= set(PLOTS)


@pytest.mark.parametrize("name", list(PLOTS))
def test_each_plot_and_table_runs_independently(ddim_inputs, tmp_path, name):
    data, _, recipe = ddim_inputs
    plot = PLOTS[name](data)
    try:
        table = TABLES[name](data)
        pd.testing.assert_frame_equal(plot.data, table.data)
        stem = tmp_path / "single" / name
        assert len(plot.save(stem, formats=["png", "pdf", "svg"])) == 3
        table.save(stem, digits=3, preview=True)
        assert stem.with_suffix(".table.png").is_file()
        assert r"\begin{tabular}" in stem.with_suffix(".tex").read_text()
        metadata = json.loads(stem.with_suffix(".plot.json").read_text())
        assert all(sha256(stem.parent / path) == digest for path, digest in metadata["output_sha256"].items())
        assert metadata["validation_scope"].startswith("Live-file hashes")
    finally:
        plot.close()
    result = render_one(name, data, recipe, output=tmp_path / "recipe", kind="both")
    assert (tmp_path / "recipe" / f"{name}.png").is_file() and (tmp_path / "recipe" / f"{name}.tex").is_file()
    assert result["reads"] == 0  # everything was already cached by the direct calls


def test_runs_all_resolves_to_the_runs_that_have_the_input(ddim_inputs):
    data, _, _ = ddim_inputs
    assert table_ddim_summary(data).parameters["runs"] == ["a"]
    assert table_ddim_curves(data).parameters["runs"] == ["a", "b"]
    with pytest.raises(DataError, match="no evaluation"):
        table_ddim_summary(data, runs=["b"])
    with pytest.raises(ValueError, match="unique runs"):
        table_ddim_curves(data, runs=["a", "zzz"])
    summary = table_ddim_summary(data, metrics=["identifier_collision", "near_collision", "coordinate_std"]).data
    assert summary.set_index("metric").value.isna().to_dict() == {
        "identifier_collision": True, "near_collision": True, "coordinate_std": False,
    }  # fmt: skip
    assert summary.set_index("metric").reference["coordinate_std"] == pytest.approx(0.288)


def test_field_metrics_undefined_for_a_type_stay_na(ddim_inputs):
    data, _, _ = ddim_inputs
    table = table_ddim_fields(data, metrics=["presence", "shape_tv", "smd", "length"]).data.set_index(["field", "metric"])
    assert np.isnan(table.loc[("age", "shape_tv"), "value"]) and np.isnan(table.loc[("email", "smd"), "value"])
    assert table.loc[("email", "shape_tv"), "value"] == pytest.approx(0.06)
    assert table.loc[("email", "length"), "reference"] == pytest.approx(25.9)
    assert table.loc[("age", "presence"), "reference"] == pytest.approx(100)
    assert np.isnan(table.loc[("email", "presence"), "reference"])  # absent from the reference rates
    plot = plot_ddim_fields(data, metrics=["presence", "smd"])
    try:
        assert sum(text.get_text() == "N/A" for text in plot.axes[0, 1].texts) == 2
        assert plot.axes[0, 0].get_yticklabels()[0].get_text() == "Blood type"
    finally:
        plot.close()
    with pytest.raises(ValueError, match="fields"):
        table_ddim_fields(data, fields=["age", "nope"])
    assert list(table_ddim_dependencies(data).data.pair) == ["age|blood_type", "blood_type|email"]
    document = _evaluation()
    document["generation"]["dependencies"] = {}
    (data.root / "evaluation/b/metrics.json").write_text(json.dumps(document))
    with pytest.raises(DataError, match="no field-pair dependencies"):
        table_ddim_dependencies(data, runs=["b"])


def test_restarted_history_keeps_the_later_segment(ddim_inputs):
    data, _, _ = ddim_inputs
    frame, superseded = data.history("a")
    assert superseded == 40 and not frame.duplicated(["step", "metric"]).any()
    table = table_ddim_curves(data, metrics=["ddim/diffusion_loss"], smooth=3)
    summary = table.data.set_index("run")
    assert summary.loc["a", "points"] == 40 and summary.loc["a", "last"] == pytest.approx(1 / 40 + 10)
    assert summary.loc["b", "last"] == pytest.approx(1 / 30) and summary.loc["b", "argmin_step"] == 30
    assert table.parameters["superseded_rows"] == {"a": 40, "b": 0}
    assert "Resumed or restarted runs (a)" in table.caption
    curves = table.extra[".curves.csv"]
    exact = curves[curves.run.eq("a")]
    assert exact.value.iloc[0] == pytest.approx(1.0) and exact.smoothed.iloc[0] != exact.value.iloc[0]
    plot = plot_ddim_curves(data, metrics=["learning_rate"], logy=["learning_rate"])
    try:
        assert all(np.isnan(line.get_ydata()[0]) for line in plot.axes[0, 0].lines)
        assert plot.axes[0, 0].get_yscale() == "log"
    finally:
        plot.close()
    with pytest.raises(DataError, match="No selected run records"):
        table_ddim_curves(data, metrics=["not/logged"])


def test_monitor_format_marks_unrecorded_runs(ddim_inputs):
    data, _, _ = ddim_inputs
    table = table_ddim_monitor_format(data)
    assert table.parameters["fields"] == ["all", "email"]
    rows = table.data.set_index(["run", "field", "check"])
    assert rows.loc[("a", "email", "template_rate"), "rate_pct"] == pytest.approx(70)
    assert rows.loc[("a", "all", "template_rate"), "step"] == 40
    assert rows.loc["b"].rate_pct.isna().all() and rows.loc["b"].step.isna().all()
    assert "not recorded, never zero (b)" in table.caption
    plot = plot_ddim_monitor_format(data)
    try:
        assert plot.axes[0, 0].get_title(loc="left") == "Run A · step 40"
        assert plot.axes[0, 1].get_title(loc="left") == "Run B · not recorded"
    finally:
        plot.close()
    with pytest.raises(DataError, match="No selected run recorded"):
        table_ddim_monitor_format(data, fields=["phone"])
    # A metric only one run logged leaves the other run out of the panel.
    plot = plot_ddim_curves(data, metrics=["ddim_monitor/parse_valid_rate"], percent=True)
    try:
        assert len(plot.axes[0, 0].lines) == 1 and plot.axes[0, 0].get_ylim()[1] == pytest.approx(100.5)
    finally:
        plot.close()


def test_evaluation_must_bind_to_the_final_checkpoint(ddim_inputs):
    data, _, _ = ddim_inputs
    (data.root / "outputs/a/summary.json").write_text(json.dumps({"final_checkpoint_sha256": "b" * 64}))
    with pytest.raises(DataError, match="not bound"):
        table_ddim_summary(data)
    (data.root / "outputs/a/summary.json").write_text(json.dumps({"final_checkpoint_sha256": SHA}))
    document = _evaluation()
    document["protocol"]["samples"] = 99
    (data.root / "evaluation/a/metrics.json").write_text(json.dumps(document))
    with pytest.raises(DataError, match="denominators"):
        table_ddim_summary(data)


def test_live_reads_are_cached_and_new_inputs_are_watched(ddim_inputs):
    data, _, _ = ddim_inputs
    table_ddim_fields(data)
    reads = dict(data.reads)
    table_ddim_fields(data)
    table_ddim_summary(data)
    assert dict(data.reads) == reads == {"json": 2}
    assert not data.changed()
    before = data.watch_stamp()
    table_ddim_curves(data)
    assert data.reads["jsonl"] == 2
    with (data.root / "outputs/b/history.jsonl").open("a") as handle:
        handle.write(json.dumps({"step": 31, "epoch": 0.8, "ddim/diffusion_loss": 0.5}) + "\n")
    assert data.changed()
    assert table_ddim_curves(data, metrics=["ddim/diffusion_loss"]).data.set_index("run").loc["b", "points"] == 31
    assert data.reads["jsonl"] == 3 and not data.changed()
    (data.root / "evaluation/b/metrics.json").write_text(json.dumps(_evaluation()))
    assert data.watch_stamp() != before
    assert table_ddim_summary(data).parameters["runs"] == ["a", "b"]
    with (data.root / "outputs/a/history.jsonl").open("a") as handle:
        handle.write("\n")
    assert data.changed()


def test_recipe_table_mode_never_builds_the_plot(ddim_inputs, tmp_path, monkeypatch):
    data, _, recipe = ddim_inputs
    monkeypatch.setitem(PLOTS, "ddim_curves", lambda *a, **kw: pytest.fail("Table mode must not construct the plot"))
    result = render_one("ddim_curves", data, recipe, output=tmp_path / "table", kind="table")
    assert result["reads"] == 2 and (tmp_path / "table/ddim_curves.tex").is_file()
    assert (tmp_path / "table/ddim_curves.curves.csv").is_file()
    assert not (tmp_path / "table/ddim_curves.png").exists()
