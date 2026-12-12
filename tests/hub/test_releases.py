"""The registry of PII-RADAR builds (`hub/releases.py`): one row per revision, shared by export and eval."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.radar.hub import releases
from tests.support.paths import REPO_ROOT


def test_the_default_revision_is_registered():
    released = releases.resolve()
    assert released.revision == releases.DEFAULT_REVISION
    assert released is releases.resolve(releases.DEFAULT_REVISION)


def test_every_revision_ships_a_card_that_exists():
    missing = [release.revision for release in releases.RELEASES.values() if not release.card_path.is_file()]
    assert not missing


def test_an_unknown_revision_names_the_registered_ones():
    with pytest.raises(KeyError, match="unknown PII-RADAR revision 'nope'"):
        releases.resolve("nope")
    with pytest.raises(KeyError, match=releases.DEFAULT_REVISION):
        releases.resolve("nope")


def test_revisions_name_distinct_runs_and_export_directories():
    runs = [str(release.checkpoint) for release in releases.RELEASES.values()]
    directories = [str(release.directory) for release in releases.RELEASES.values()]
    assert len(set(runs)) == len(runs)
    assert len(set(directories)) == len(directories)
    assert str(releases.resolve().directory) == "outputs/hub/PII-RADAR"


def test_the_overrides_point_an_evaluator_at_the_revisions_own_checkpoint():
    for release in releases.RELEASES.values():
        overrides = release.overrides()
        assert f"experiment_name={release.run}" in overrides
        assert f"preset={release.preset}" in overrides
        # The checkpoint lies inside the run experiment_name= names -- its final
        # model.pth, or one of its saved checkpoints -- and restores that run's
        # config, so naming the revision cannot point the run and the weights apart.
        assert f"evaluation.target_ckpt_path={release.checkpoint}" in overrides
        assert release.checkpoint.is_relative_to(releases.RUNS / release.run)
        # `run_config_path` looks in the checkpoint's directory and its parent.
        assert release.run_config.parent in (release.checkpoint.parent, release.checkpoint.parent.parent)
        assert all(path.is_relative_to(releases.RUNS / release.run) for path in release.checkpoint_paths)


def test_a_new_row_needs_only_a_revision_and_a_run():
    """Adding a build is one line: everything else defaults."""
    trial = releases.Release(revision="experiment", run="radar_experiment", description="a trial")
    assert str(trial.directory) == "outputs/hub/PII-RADAR-experiment"
    assert str(trial.checkpoint) == "outputs/radar/radar_experiment/model.pth"
    assert trial.card_path == releases.resolve().card_path
    assert trial.pool == releases.DEFAULT_POOL


def test_snapshots_sort_by_step_and_the_final_checkpoint_after_them():
    final, late, early = (Path("run/model.pth"), Path("run/checkpoint-781/model.pth"), Path("run/checkpoint-78/model.pth"))
    assert sorted([final, late, early], key=releases._training_order) == [early, late, final]


def test_the_registry_imports_without_torch():
    """The eval launcher resolves a revision before it allocates anything."""
    probe = "import sys; import src.radar.hub.releases; print('torch' in sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    assert loaded.stdout.strip() == "False"
