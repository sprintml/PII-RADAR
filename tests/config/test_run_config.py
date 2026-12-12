"""Evaluation reloads the model (and mixture) from the run it scores, via the run's resolved_config.yaml."""

import pytest
from omegaconf import OmegaConf

from src.edit_regen.config import (
    RESOLVED_CONFIG_FILENAME,
    args_from_config,
    compose_config,
    run_config_path,
    with_run_model_config,
)
from tests.config.helpers import TEXT, save_run



def test_evaluation_rebuilds_the_model_from_the_run_it_scores(tmp_path):
    """The preset picks the benchmark; the run's own config picks the model."""
    save_run(
        tmp_path,
        overrides=[
            TEXT,
            "model.architecture.upsample_factor=3",
            # A LoRA rank and a trainable set the composed preset does not name.
            "model.lora.rank=8",
            "model.lora.alpha=8.0",
            "model.trainable.components=[loras,copy_gate]",
        ],
    )
    # The eval side composes the preset's defaults: the cache's factor of ten,
    # rank-64 LoRAs and the preset's trainables rather than the trained ones.
    composed = compose_config(
        config_name="evaluate", overrides=[TEXT, f"trainer.output_dir={tmp_path}"]
    )
    assert composed.model.architecture.upsample_factor == 10

    restored = with_run_model_config(composed, overrides=[])
    model_args, _, _ = args_from_config(restored)
    assert model_args.upsample_factor == 3
    assert composed.model.lora.rank == 64
    assert restored.model.lora.rank == 8
    assert restored.model.lora.alpha == pytest.approx(8.0)
    assert list(restored.model.trainable.components) == ["loras", "copy_gate"]
    # Only the model moves: the evaluation and data sections stay the caller's.
    assert restored.evaluation.target_ckpt_path == composed.evaluation.target_ckpt_path
    assert restored.data.tasks == composed.data.tasks


def test_run_model_config_reads_a_snapshot_and_yields_to_the_command_line(tmp_path):
    save_run(tmp_path, overrides=[TEXT, "model.architecture.upsample_factor=10"])
    # A snapshot lives one directory below the run's resolved config.
    snapshot = tmp_path / "best_validation"
    snapshot.mkdir()
    assert run_config_path(snapshot / "model.pth") == tmp_path / RESOLVED_CONFIG_FILENAME

    composed = compose_config(
        config_name="evaluate",
        overrides=[
            TEXT,
            f"evaluation.target_ckpt_path={snapshot / 'model.pth'}",
            "model.architecture.upsample_factor=3",
        ],
    )
    restored = with_run_model_config(composed, overrides=["model.architecture.upsample_factor=3"])
    # Named on the command line, so it survives; everything else is the run's.
    assert restored.model.architecture.upsample_factor == 3
    assert restored.model.architecture.llm_name == "text_profile_conditioned_regen_qwen3"


def test_a_checkpoint_without_a_run_config_keeps_the_composed_preset(tmp_path):
    composed = compose_config(
        config_name="evaluate", overrides=[TEXT, f"trainer.output_dir={tmp_path}"]
    )
    restored = with_run_model_config(composed, overrides=[])
    assert restored.model == composed.model


def test_evaluation_scores_a_run_under_the_mixture_it_trained_on(tmp_path):
    """A checkpoint's benchmarks score the mixture its run names, whatever preset."""
    save_run(tmp_path, overrides=[TEXT, "data.mixture=other"])
    checkpoint = f"evaluation.target_ckpt_path={tmp_path / 'model.pth'}"
    composed = compose_config(config_name="evaluate", overrides=[TEXT, checkpoint])
    assert composed.data.mixture == "v7"
    assert with_run_model_config(composed, overrides=[]).data.mixture == "other"


def test_a_mixture_named_on_the_command_line_is_the_callers(tmp_path):
    save_run(tmp_path, overrides=[TEXT, "data.mixture=other"])
    pinned = compose_config(
        config_name="evaluate",
        overrides=[
            TEXT,
            f"evaluation.target_ckpt_path={tmp_path / 'model.pth'}",
            "data.mixture=v7",
        ],
    )
    assert with_run_model_config(pinned, overrides=["data.mixture=v7"]).data.mixture == "v7"


def test_a_run_that_predates_mixtures_trained_on_v7(tmp_path):
    older = tmp_path / "older"
    older.mkdir()
    save_run(older, overrides=[TEXT])
    saved = OmegaConf.load(older / RESOLVED_CONFIG_FILENAME)
    del saved.data["mixture"]
    OmegaConf.save(saved, older / RESOLVED_CONFIG_FILENAME)
    other = compose_config(
        config_name="evaluate",
        overrides=[TEXT, "data.mixture=other", f"evaluation.target_ckpt_path={older / 'model.pth'}"],
    )
    assert with_run_model_config(other, overrides=[]).data.mixture == "v7"
