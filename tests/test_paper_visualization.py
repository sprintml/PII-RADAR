"""Single-visual correctness, isolation, cache behavior and the live edit loop."""

import json
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from src.edit_regen.visualization.data import MEAN, DataError, sha256, write_json
from src.edit_regen.visualization.paper import (
    FORMAT_FIELDS,
    MODE_FIELDS,
    PLOTS,
    TABLES,
    PaperStyle,
    plot_global_format,
    plot_mode_concentration,
    plot_templates_mac_address,
    table_global_format,
    table_templates_mac_address,
)
from src.edit_regen.visualization.paper_cli import read_recipe, render_one
from src.edit_regen.visualization.paper_data import PaperData


@pytest.fixture
def paper_inputs(tmp_path):
    root = tmp_path / "plot_data"
    fields = list(dict.fromkeys([*FORMAT_FIELDS, *MODE_FIELDS]))
    config = {
        "version": 1,
        "repository_root": str(tmp_path),
        "data_root": "plot_data",
        "output_root": "plots_out",
        "subsets": ["ours", "mockaroo"],
        "vae": {
            "stages": [
                {
                    "label": f"ep{epoch}",
                    "epoch": epoch,
                    "directory": f"ep{epoch}",
                    "checkpoint_prefix": str(epoch),
                    "format_loss": epoch == 16,
                }
                for epoch in [3, 16]
            ]
        },
    }
    config_path = tmp_path / "catalog.yaml"
    config_path.write_text(yaml.safe_dump(config))
    for epoch in [3, 16]:
        for subset in config["subsets"]:
            directory = root / "vae" / f"ep{epoch}" / subset
            write_json(
                directory / "manifest.json", {"checkpoint_sha256": f"{epoch}abc"}
            )
            frames = {
                name: []
                for name in [
                    "field_format",
                    "field_diversity",
                    "field_format_templates",
                ]
            }
            for route in ["target", MEAN]:
                for field in fields:
                    base = {
                        "field": field,
                        "route": route,
                        "source": "target" if route == "target" else "predicted",
                    }
                    coverage = (
                        0 if subset == "mockaroo" and field == "date_of_birth" else 0.98
                    )
                    match = (
                        coverage if route == "target" else (0.71 if epoch == 3 else 0.9)
                    )
                    frames["field_format"].append(
                        {
                            **base,
                            "values": 1000,
                            "template_match_rate": match,
                            "region_template_match_rate": match * 0.9,
                            "relaxed_template_match_rate": match,
                        }
                    )
                    frames["field_diversity"].append(
                        {
                            **base,
                            "values": 1000,
                            "top1_share": 0.01 if route == "target" else 0.03,
                            "distinct_ratio": 0.8 if route == "target" else 0.4,
                        }
                    )
                    if field == "mac_address":
                        templates = [
                            "D2:D2",
                            "D4.D4",
                            "AD:AD" if route == "target" else "aD:aD",
                        ]
                        for rank, template in enumerate(templates, 1):
                            frames["field_format_templates"].append(
                                {
                                    **base,
                                    "rank": rank,
                                    "template": template,
                                    "count": 10 - rank,
                                    "share": (10 - rank) / 1000,
                                }
                            )
            for name, rows in frames.items():
                path = directory / "metrics" / f"{name}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(path, index=False)
    index = {
        "files": [
            {"path": str(path.relative_to(root)), "sha256": sha256(path)}
            for path in root.rglob("*")
            if path.is_file()
        ],
        "derived_files": [],
    }
    write_json(root / "bundle.json", index)
    recipe = {
        "version": 1,
        "shared": {"subsets": ["ours", "mockaroo"], "epoch": 16, "formats": ["png"]},
        "visuals": {name: {} for name in PLOTS},
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    return PaperData(config_path), config_path, recipe_path


def test_selected_reads_are_cached_and_no_full_bundle_exists(paper_inputs):
    data, _, _ = paper_inputs
    first = table_global_format(data)
    assert data.csv_reads == 2
    assert len(first.data) == 10
    assert first.data.reconstruction_pct.eq(90).all()
    assert first.data.target_pct.eq(98).all()
    assert len(first.sources) == 4  # two CSVs and their two checkpoint manifests
    assert all(
        "field_format.csv" in key or "manifest.json" in key for key in first.sources
    )
    for function in list(TABLES.values())[:3]:
        function(data)
    assert data.csv_reads == 2
    # Mutable result frames cannot change cached inputs.
    first.data.loc[0, "reconstruction_pct"] = -1
    assert table_global_format(data).data.reconstruction_pct.eq(90).all()
    table_templates_mac_address(data)
    reads = data.csv_reads
    table_templates_mac_address(data)
    assert data.csv_reads == reads


def test_cache_detects_tampering_and_accepts_explicit_recollection(paper_inputs):
    data, _, _ = paper_inputs
    table_global_format(data)
    path = data.root / "vae/ep16/ours/metrics/field_format.csv"
    frame = pd.read_csv(path)
    frame.loc[frame.route.eq(MEAN), "template_match_rate"] = 0.6
    frame.to_csv(path, index=False)
    assert data.changed()
    with pytest.raises(DataError, match="integrity check failed"):
        table_global_format(data)
    index_path = data.root / "bundle.json"
    index = json.loads(index_path.read_text())
    for item in index["files"]:
        if item["path"] == str(path.relative_to(data.root)):
            item["sha256"] = sha256(path)
    write_json(index_path, index)
    result = table_global_format(data)
    assert (
        result.data.loc[result.data.subset.eq("ours"), "reconstruction_pct"]
        .eq(60)
        .all()
    )
    assert not data.changed()


def test_zero_inventory_coverage_is_not_a_model_failure(paper_inputs):
    data, _, _ = paper_inputs
    result = plot_global_format(data, fields=["date_of_birth"], subsets=["mockaroo"])
    try:
        assert np.isnan(result.data.reconstruction_pct.iloc[0])
        assert result.data.target_pct.iloc[0] == 0
        assert not result.data.available.iloc[0]
        assert any(text.get_text() == "N/A" for text in result.axes[0, 0].texts)
        assert all(len(line.get_xdata()) == 0 for line in result.axes[0, 0].lines)
    finally:
        result.close()


def test_template_mass_is_exact_unrenormalized_and_missing_stays_unknown(paper_inputs):
    data, _, _ = paper_inputs
    result = table_templates_mac_address(data)
    assert len(result.data) == 6
    np.testing.assert_allclose(result.data.top_k_mass_pct, 2.4)
    assert "independently" in result.caption
    assert set(result.data.epoch) == {3, 16}
    detail = plot_templates_mac_address(
        data, view="templates", templates=["AD:AD"], subsets=["ours"]
    )
    try:
        assert np.isnan(detail.data.reconstruction_pct.iloc[0])
        assert detail.data.target_pct.iloc[0] == pytest.approx(0.7)
        # A known target remains visible even if its predicted listing is absent.
        assert any(
            len(line.get_xdata()) == 1 and np.allclose(line.get_xdata(), [0.7])
            for line in detail.axes[0, 0].lines
        )
        assert detail.axes[0, 0].get_yticklabels()[0].get_text() == "AD:AD"
    finally:
        detail.close()
    with pytest.raises(ValueError, match="top_k"):
        table_templates_mac_address(data, top_k=21)
    with pytest.raises(DataError, match="fully listed"):
        table_templates_mac_address(data, top_k=4)


@pytest.mark.parametrize("name", list(PLOTS))
def test_each_plot_and_table_runs_independently(paper_inputs, tmp_path, name):
    data, _, _ = paper_inputs
    plot = PLOTS[name](data)
    try:
        table = TABLES[name](data)
        pd.testing.assert_frame_equal(plot.data, table.data)
        stem = tmp_path / "single" / name
        paths = plot.save(stem, formats=["png", "pdf", "svg"])
        assert len(paths) == 3
        table.save(stem, digits=3, preview=True)
        assert stem.with_suffix(".table.png").is_file()
        assert r"\begin{tabular}" in stem.with_suffix(".tex").read_text()
        metadata = json.loads(stem.with_suffix(".plot.json").read_text())
        assert all(
            sha256(stem.parent / path) == digest
            for path, digest in metadata["output_sha256"].items()
        )
        assert "per_profile" not in str(metadata["selected_input_sha256"])
        assert not (stem.parent / "figures.pdf").exists()
        assert not (stem.parent / "manifest.json").exists()
    finally:
        plot.close()


def test_style_selection_and_axes_are_tinkerable(paper_inputs):
    data, _, _ = paper_inputs
    style = PaperStyle(
        width_pt=300,
        height_in=2.1,
        font_size=9,
        xlim=(70, 101),
        colors={"ours": "#123456"},
        labels={"passport": "Travel ID"},
        legend=False,
    )
    result = plot_global_format(
        data, fields=["passport", "email"], subsets=["ours"], epoch=3, style=style
    )
    try:
        assert result.figure.get_figwidth() * 72.27 == pytest.approx(300)
        assert result.figure.get_figheight() == pytest.approx(2.1)
        assert result.axes[0, 0].get_xlim() == pytest.approx((70, 101))
        assert [label.get_text() for label in result.axes[0, 0].get_yticklabels()] == [
            "Travel ID",
            "Email",
        ]
        assert not result.figure.legends
        assert result.data.reconstruction_pct.eq(71).all()
        result.axes[0, 0].set_xlabel("Custom label")
        assert result.axes[0, 0].get_xlabel() == "Custom label"
    finally:
        result.close()
    with pytest.raises(ValueError, match="fields"):
        table_global_format(data, fields=["not-a-field"])
    with pytest.raises(ValueError, match="epoch"):
        table_global_format(data, epoch=5)


def test_recipe_single_table_has_fast_png_preview_without_plot(
    paper_inputs, tmp_path, monkeypatch
):
    data, _, recipe = paper_inputs
    monkeypatch.setitem(
        PLOTS,
        "global_format",
        lambda *a, **kw: pytest.fail("Table mode must not construct the plot"),
    )
    output = tmp_path / "just_table"
    result = render_one("global_format", data, recipe, output=output, kind="table")
    assert result["csv_reads"] == 2
    assert (output / "global_format.tex").is_file()
    assert (output / "global_format.table.png").is_file()
    assert not (output / "global_format.png").exists()
    assert not (output / "regional_format.tex").exists()
    assert (
        render_one("global_format", data, recipe, output=output, kind="table")[
            "csv_reads"
        ]
        == 0
    )


def test_custom_mode_title_does_not_overlap_legend(paper_inputs):
    data, _, _ = paper_inputs
    plot = plot_mode_concentration(
        data,
        style=PaperStyle(width_pt=480, title="Identifier concentration at epoch 16"),
    )
    try:
        plot.figure.canvas.draw()
        renderer = plot.figure.canvas.get_renderer()
        title = plot.figure._suptitle.get_window_extent(renderer)
        legend = plot.figure.legends[0].get_window_extent(renderer)
        assert not title.overlaps(legend)
    finally:
        plot.close()


def test_recipe_overrides_and_typo_rejection(paper_inputs):
    _, _, recipe = paper_inputs
    value = yaml.safe_load(recipe.read_text())
    value["shared"]["style"] = {"width_pt": 230, "font_size": 8}
    value["visuals"]["global_format"] = {"style": {"width_pt": 480}, "kind": "both"}
    recipe.write_text(yaml.safe_dump(value))
    _, style, kind, formats, _ = read_recipe(recipe, "global_format", dpi=200)
    assert style.width_pt == 480 and style.font_size == 8 and style.dpi == 200
    assert kind == "both" and formats == ["png"]
    value["shaerd"] = {}
    recipe.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="Unknown recipe"):
        read_recipe(recipe, "global_format")


def test_watch_reuses_inputs_survives_invalid_yaml_and_updates_one_visual(
    paper_inputs, tmp_path
):
    _, config, recipe = paper_inputs
    output, log = tmp_path / "watched", tmp_path / "watch.log"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.edit_regen.visualization",
        "paper",
        "--visual",
        "global_format",
        "--config",
        str(config),
        "--recipe",
        str(recipe),
        "--output",
        str(output),
        "--watch",
    ]

    def wait_until(predicate):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        pytest.fail(f"Watcher timeout: {log.read_text()}")

    with log.open("w") as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            preview = output / "global_format.png"
            wait_until(lambda: log.exists() and '"csv_reads": 2' in log.read_text())
            original = sha256(preview)
            valid_recipe = recipe.read_text()
            recipe.write_text("shared: [\n")
            wait_until(lambda: "Preview unchanged:" in log.read_text())
            assert sha256(preview) == original
            value = yaml.safe_load(valid_recipe)
            value["visuals"]["global_format"] = {"style": {"width_pt": 480}}
            recipe.write_text(yaml.safe_dump(value))
            wait_until(lambda: '"csv_reads": 0' in log.read_text())
            assert sha256(preview) != original
            assert {p.name for p in output.glob("*.png")} == {"global_format.png"}
        finally:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=10)
    assert process.returncode == 0
