"""Figure families and the shipped recipes (`visualization.paper`): rendering and recipe consistency."""

import json
from pathlib import Path

import pytest
import yaml

from tests.visualization.builders import reader_for
from src.edit_regen.visualization import extraction, mia, paper
from src.edit_regen.visualization.__main__ import parser, run
from src.edit_regen.visualization.paper import Family, families
from tests.support.paths import REPO_ROOT

LIVE_INPUTS = ("informia/long_stories_short_random", "extraction/long_stories", "benchmark")


def test_render_writes_png_and_pdf_and_nothing_else(mia_inputs):
    data = reader_for(mia, mia_inputs)
    name = "mia_joint_random_detection_relation"
    family = Family(mia_inputs["recipe"])
    assert family.output == paper.OUTPUT_ROOT / "panels"
    result = family.render(name, data, output=mia_inputs["output"])
    assert [Path(path).suffix for path in result["paths"]] == [".png", ".pdf"]
    assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    assert sorted(p.name for p in mia_inputs["output"].iterdir()) == [f"{name}.pdf", f"{name}.png"]


def test_extraction_renders_every_recipe_visual_as_png_and_pdf(extraction_inputs):
    data = reader_for(extraction, extraction_inputs)
    for name in yaml.safe_load(extraction_inputs["recipe"].read_text())["visuals"]:
        result = Family(extraction_inputs["recipe"]).render(name, data, output=extraction_inputs["output"])
        assert all(Path(path).stat().st_size > 100 for path in result["paths"])
    names = sorted(p.name for p in extraction_inputs["output"].iterdir())
    assert names == sorted(f"{n}.{ext}" for n in ("extraction_joint_gain_relation", "extraction_methods_gain")
                           for ext in ("pdf", "png"))  # fmt: skip


def test_shipped_recipes_draw_every_panel_into_a_figure_from_rated_strategies():
    rates = yaml.safe_load((paper.CONFIG_DIR / "mia_detection.yaml").read_text())["rates"]["long_stories"]
    index = paper.visual_index()  # every visual belongs to one family
    shipped = families()
    figures = shipped.pop("figures")
    assert figures.output == paper.OUTPUT_ROOT and figures.reader == "combined"
    used = []
    for name in figures.visuals():
        options, _ = figures.options(name)
        used += options.get("panels") or [options["panel"]]
    # Every panel is part of a figure: nothing is drawn that the paper does not include.
    assert set(used) == set(index) - set(figures.visuals())
    for family in shipped.values():
        recipe = yaml.safe_load(family.recipe.read_text())
        assert family.output == paper.OUTPUT_ROOT / "panels" and family.module().plot
        assert recipe["data_root"].startswith("outputs/plot_data/")
        for name in family.visuals():
            options, _ = family.options(name)
            for strategy in options.get("strategies", []) if family.reader == "mia" else []:
                rated = strategy.removesuffix("_masked")
                assert all(rated in rates[pii] for pii in rates), f"{name}: {strategy} has no rate"
            assert not set(options.get("runs", [])) & set(options.get("reference_runs", []))


@pytest.mark.skipif(
    not all((REPO_ROOT / "outputs" / "plot_data" / data).exists() for data in LIVE_INPUTS),
    reason="the live inputs are not linked on this machine",
)
def test_shipped_figures_render_from_the_live_inputs(tmp_path, capsys):
    run(parser().parse_args(["--output", str(tmp_path), "--dpi", "72"]))
    rendered = [json.loads(line)["visual"] for line in capsys.readouterr().out.splitlines()]
    assert rendered == families()["figures"].visuals()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{name}.{ext}" for name in rendered
                                                                for ext in ("pdf", "png"))  # fmt: skip
