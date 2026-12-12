"""The command line (`python -m src.edit_regen.visualization`): figure rendering, previews, listing and `--watch`."""

import json
import signal
import subprocess
import sys
import time

import pytest

from tests.visualization.builders import pd, write_figures
from src.edit_regen.visualization import paper
from src.edit_regen.visualization.__main__ import main, parser, run
from tests.support.paths import REPO_ROOT

PANEL = "mia_joint_detection_relation"
RANDOM_PANEL = "mia_joint_random_detection_relation"


def rendered_visuals(capsys):
    return [json.loads(line)["visual"] for line in capsys.readouterr().out.splitlines()]


@pytest.fixture
def figures_cli(mia_inputs, monkeypatch):
    """The MIA family with two figures defined, and the `--config`/`--output` arguments of its CLI."""
    monkeypatch.setattr(paper, "CONFIG_DIR", paper.CONFIG_DIR)  # --config moves it for the process
    write_figures(mia_inputs["config"], {
        "teaser": {"panel": PANEL},
        "row": {"panels": [PANEL, RANDOM_PANEL]},
    })  # fmt: skip
    return str(mia_inputs["config"]), mia_inputs["output"]


def test_the_cli_renders_only_the_figures_as_png_and_pdf(figures_cli, capsys):
    config, output = figures_cli
    run(parser().parse_args(["--config", config, "--output", str(output)]))
    assert rendered_visuals(capsys) == ["teaser", "row"]
    assert sorted(p.name for p in output.iterdir()) == ["row.pdf", "row.png", "teaser.pdf", "teaser.png"]


def test_the_cli_previews_a_single_panel(figures_cli, capsys):
    config, output = figures_cli
    run(parser().parse_args(["--config", config, "--output", str(output / "preview"), "--visual", RANDOM_PANEL]))
    assert rendered_visuals(capsys) == [RANDOM_PANEL]


def test_the_cli_lists_figures_before_panels(figures_cli, capsys):
    config, _ = figures_cli
    run(parser().parse_args(["--config", config, "--list-visuals"]))
    assert capsys.readouterr().out.split() == ["teaser", "row", PANEL, RANDOM_PANEL]


def test_the_cli_rejects_an_unknown_visual(figures_cli, capsys):
    config, _ = figures_cli
    with pytest.raises(SystemExit):
        main(["--config", config, "--visual", "mystery_plot"])
    assert "Unknown visuals" in capsys.readouterr().err


def test_watch_rerenders_on_recipe_and_input_changes_and_survives_invalid_yaml(mia_inputs):
    log = mia_inputs["output"].parent / "watch.log"
    command = [sys.executable, "-m", "src.edit_regen.visualization", "--visual", PANEL,
               "--config", str(mia_inputs["config"]), "--output", str(mia_inputs["output"]), "--watch"]  # fmt: skip
    image = mia_inputs["output"] / f"{PANEL}.png"
    with log.open("w") as stdout:
        process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT, cwd=REPO_ROOT)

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
