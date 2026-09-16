"""The profile-LM preset, its recipe, and how it reaches its trainer."""

from types import SimpleNamespace

import pytest

from src.edit_regen.config import (
    args_from_config,
    component_configs_from_config,
    compose_config,
)
from src.edit_regen.config.arguments import SMOLLM_REPOSITORY, SMOLLM_REVISION
from src.edit_regen.data import DataMode
from src.edit_regen.trainer import factory
from src.edit_regen.trainer.profile_lm import ProfileLMTrainer


def _config():
    return compose_config(overrides=["preset=profile_lm/smollm_135m"])


def test_the_preset_is_a_stock_causal_lm_with_no_adapter_of_any_kind():
    """Every parameter trains: there is nothing to freeze and nothing to inject."""
    config = _config()
    assert config.experiment_name == "profile_lm_smollm_135m"
    assert config.model.architecture.name == "profile_lm_smollm"
    assert config.model.architecture.llm_name == "profile_lm_smollm"
    assert config.model.backbone.model_name_or_path == SMOLLM_REPOSITORY
    assert config.model.backbone.revision == SMOLLM_REVISION
    for group in ("encoder", "projector", "vae", "ddim", "lora", "trainable"):
        assert group not in config.model
    assert "initialization_ckpt_path" not in config.model.architecture

    components = component_configs_from_config(config)
    assert not {name: value for name, value in components.items() if value is not None}

    model_args, _, _ = args_from_config(config)
    assert model_args.pretrained_ckpt_path is None
    assert model_args.initialization_ckpt_path is None
    assert model_args.attn_implementation == "sdpa"


def test_the_recipe_is_one_compute_optimal_pass():
    """2.50B tokens against 134.5M parameters is one epoch, not several."""
    config = _config()
    _, data_args, training = args_from_config(config)
    assert training.trainer_class == "ProfileLMTrainer"
    assert training.num_train_epochs == 1
    assert training.output_dir == "outputs/profile_lm/profile_lm_smollm_135m"
    assert training.global_train_batch_size == 1024
    assert training.per_device_train_batch_size == 128
    assert training.learning_rate == pytest.approx(3e-4)
    assert str(training.lr_scheduler_type) == "SchedulerType.COSINE"
    assert training.warmup_steps == pytest.approx(0.02)
    assert training.adam_beta2 == pytest.approx(0.95)
    assert training.weight_decay == pytest.approx(0.1)
    assert training.max_grad_norm == pytest.approx(1.0)
    assert training.bf16 and not training.fp16
    assert not training.gradient_checkpointing
    # Profiles are near-uniform in length, so grouping replaces packing.
    assert training.train_sampling_strategy == "group_by_length"
    assert not data_args.pack_conversations


def test_the_sampling_validation_defaults_to_the_learned_distribution():
    """Temperature 1.0: diversity and marginals mean nothing under a cut."""
    _, _, training = args_from_config(_config())
    assert training.generation_temperature == pytest.approx(1.0)
    assert training.generation_top_p == pytest.approx(1.0)
    assert training.generation_top_k == 0
    assert training.generation_eval_steps == 1000
    assert training.generation_eval_samples == 512
    assert training.generation_reference_samples == 20000
    assert training.generation_format_inventories == [
        "data/format_inventory/ten_m_ours_1m.json",
        "data/format_inventory/ten_m_mockaroo_1m.json",
    ]
    # Held-out loss is the HF loop's job and is wired up, unlike the ReGen
    # recipes whose objective it cannot score.
    assert training.eval_strategy == "steps" or str(training.eval_strategy) == "IntervalStrategy.STEPS"
    assert training.eval_steps == 1000


@pytest.mark.parametrize(
    "name",
    [
        "generation_temperature",
        "generation_top_p",
        "generation_eval_steps",
        "generation_eval_samples",
    ],
)
def test_degenerate_sampling_knobs_are_refused(name):
    bad = {"generation_top_p": 1.5}.get(name, 0)
    with pytest.raises(ValueError, match=name):
        args_from_config(_config(), **{name: bad})


def test_the_tasks_read_the_profile_lm_cache_and_name_their_build():
    from src.edit_regen.data.registry import TASKS

    config = _config()
    assert config.data.tasks == ["profile_lm_ours_train", "profile_lm_mockaroo_train"]
    assert config.data.eval_tasks == [
        "profile_lm_ours_validation",
        "profile_lm_mockaroo_validation",
    ]
    for task in (*config.data.tasks, *config.data.eval_tasks):
        assert TASKS[task]["_target_"].endswith(".CachedProfileLMDataset")
        assert "precompute_profile_lm.bash" in TASKS[task]["precompute_command"]


def test_the_trainer_is_reached_through_the_auto_inference(monkeypatch):
    captured = {}

    def fake_get_trainer(selected_class, *args, **kwargs):
        captured.update(selected_class=selected_class, kwargs=kwargs)
        return SimpleNamespace(train_dataset=None, add_callback=lambda callback: None)

    monkeypatch.setattr(factory, "_get_trainer", fake_get_trainer)
    monkeypatch.setattr(factory, "_profile_lm_eval_dataset", lambda *a, **k: "eval")
    monkeypatch.setattr(
        "src.edit_regen.evaluation.profile_lm.resolve_generation_keys",
        lambda dataset: ("region", "sex"),
    )
    training_args = SimpleNamespace(
        trainer_class="ProfileLMTrainer",
        generation_eval_steps=10,
        generation_eval_samples=4,
        generation_reference_samples=8,
        generation_max_new_tokens=32,
        generation_temperature=1.0,
        generation_top_p=1.0,
        generation_top_k=0,
        generation_seed=1,
        generation_format_inventories=None,
    )
    factory.get_trainer(None, None, None, training_args)
    assert captured["selected_class"] is ProfileLMTrainer
    assert captured["kwargs"]["data_mode"] is DataMode.TEXT
    # The held-out split is handed in, not left as None the way it is for the
    # recipes the HF evaluation loop cannot score.
    assert captured["kwargs"]["eval_dataset"] == "eval"
