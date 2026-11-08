import json
from pathlib import Path

import pytest

from src.edit_regen.config import (
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    args_from_config,
    compose_config,
    experiment_name,
    parse_args,
    save_args,
)


# train.yaml has no default preset; tests of preset-independent behaviour pin
# the text-conditioned ReGen preset.
TEXT = "preset=regen/text_profile_ctc"


def test_args_from_config_and_cli_precedence(tmp_path):
    config = compose_config(overrides=[TEXT])
    model, data, training = args_from_config(config)
    assert model.model_name_or_path == "Qwen/Qwen3-0.6B"
    assert model.llm_name == "text_profile_conditioned_regen_qwen3"
    assert model.attn_implementation == "sdpa"
    assert data.tasks == ["template_profile_en_train"]
    assert training.learning_rate == pytest.approx(1e-4)
    assert training.lr_scheduler_type == "constant"
    # global_train_batch_size 128 over one rank of 8.
    assert training.gradient_accumulation_steps == 16
    assert training.trainer_class == "ProfileConditionedReGenTrainer"
    assert training.train_sampling_strategy == "group_by_length"

    config = compose_config(
        overrides=[
            TEXT,
            f"trainer.output_dir={tmp_path}",
            "trainer.learning_rate=0.5",
            "data.eval_num_samples=512",
            "trainer.report_to=none",
        ]
    )
    _, data, training = parse_args(config, save_config=False)
    assert training.learning_rate == pytest.approx(0.5)
    assert data.eval_num_samples == 512
    assert training.output_dir == str(tmp_path)


@pytest.mark.parametrize(
    "trainer_class",
    ["Trainer", "ReGenTrainer", "ProfileLMTrainer"],
)
def test_explicit_trainer_class_bypasses_automatic_inference(trainer_class):
    config = compose_config(overrides=[TEXT, f"trainer.trainer_class={trainer_class}"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == trainer_class


def test_unknown_trainer_class_is_rejected():
    config = compose_config(overrides=[TEXT, "trainer.trainer_class=UnknownTrainer"])
    with pytest.raises(ValueError, match="Unknown trainer_class"):
        args_from_config(config)


def test_automatic_trainer_class_uses_standard_trainer_for_non_regen_model():
    # The ReGen recipe leaves trainer_class on `auto`.
    config = compose_config(overrides=[TEXT, "model.architecture.llm_name=qwen3"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == "Trainer"


def test_orthogonal_groups_compose_on_top_of_a_preset():
    config = compose_config(
        overrides=[
            TEXT,
            "data/conditioned=templates_multilingual_300k",
            "trainer.learning_rate=1e-5",
        ]
    )
    _, data, training = args_from_config(config)
    # The preset names its run explicitly; a data-group swap must not rename it.
    assert experiment_name(config) == "regen_text_profile_ctc"
    assert data.tasks == ["template_profile_multilingual_300k_train"]
    assert training.learning_rate == pytest.approx(1e-5)
    assert training.trainer_class == "ProfileConditionedReGenTrainer"


def test_validation_and_saved_config(tmp_path):
    model = TextModelArguments(model_name_or_path="model", llm_name="smol")
    data = TextDataArguments(tasks="task")
    training = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    output = save_args(model, data, training)
    payload = json.loads(output.read_text())
    assert payload["model_args"]["llm_name"] == "smol"
    assert payload["training_args"]["output_dir"] == str(tmp_path)

    training.lambda_copy = -1
    with pytest.raises(ValueError, match="lambda_copy"):
        training.validate_regen_loss_weights()


def test_global_batch_size_tracks_world_size(monkeypatch, tmp_path):
    # global_train_batch_size=128 over 16 ranks of 8 needs no accumulation.
    monkeypatch.setenv("WORLD_SIZE", "16")
    config = compose_config(
        overrides=[
            TEXT,
            f"trainer.output_dir={tmp_path}",
            "trainer.report_to=none",
        ]
    )
    _, _, training = args_from_config(config)
    assert training.gradient_accumulation_steps == 1

    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="must be divisible"):
        args_from_config(config)


PRESET_DIR = Path("config/run/preset")
PRESETS = sorted(
    str(path.relative_to(PRESET_DIR).with_suffix(""))
    for path in PRESET_DIR.rglob("*.yaml")
)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_composes_and_materializes(preset):
    config = compose_config(overrides=[f"preset={preset}"])
    model, data, training = args_from_config(config)
    assert model.llm_name
    assert data.tasks
    assert training.trainer_class != "auto"
    assert experiment_name(config)


@pytest.mark.parametrize(
    ("override", "expected_path"),
    [
        ("num_train_epochs=5", "trainer.num_train_epochs"),
        ("max_steps=100", "trainer.max_steps"),
        ("eval_num_samples=10", "data.eval_num_samples"),
        ("lerning_rate=1e-5", "trainer.learning_rate"),
        ("upsample_factor=4", "model.architecture.upsample_factor"),
    ],
)
def test_root_level_override_is_rejected_with_the_right_path(override, expected_path):
    config = compose_config(overrides=[TEXT, f"+{override}"])
    with pytest.raises(ValueError) as error:
        args_from_config(config)
    message = str(error.value)
    assert override.split("=")[0] in message
    assert expected_path in message


def test_component_configs_are_none_when_the_preset_omits_them():
    from src.edit_regen.config import component_configs_from_config

    # The text-conditioned ReGen keeps only the decoder groups, and trains the
    # dense decoder, so it carries no LoRA group at all.
    text = component_configs_from_config(compose_config(overrides=[TEXT]))
    assert set(text) == {"decoder_lora_config", "trainable_components_config"}
    assert text["decoder_lora_config"] is None
    assert tuple(text["trainable_components_config"].components) == (
        "full_decoder", "copy_gate", "frame_expand",
    )
    with_lora = component_configs_from_config(
        compose_config(overrides=[TEXT, "+model/lora=rank64", "model/trainable=loras_heads"])
    )
    assert with_lora["decoder_lora_config"].rank == 64
    # The profile LM is a stock causal LM: every parameter trains, no group applies.
    profile_lm = component_configs_from_config(
        compose_config(overrides=["preset=profile_lm/smollm_135m"])
    )
    assert all(value is None for value in profile_lm.values())


def test_list_params_marks_exactly_the_keys_needing_a_plus():
    from hydra.errors import ConfigCompositionException

    from src.edit_regen.config import config_to_dict
    from src.edit_regen.config.list_params import rows

    overrides = [TEXT]
    payload = config_to_dict(compose_config(overrides=overrides))
    listed, unselected = rows(payload)
    assert "model.lora" in unselected
    statuses = {path: status for path, _, _, status in listed}
    assert statuses["trainer.learning_rate"] == "set"
    assert statuses["trainer.max_steps"] == "needs +"

    # A bare override must compose for every "set" key and fail for every
    # "needs +" key, otherwise the listing is lying.
    for path, status in [
        ("trainer.learning_rate", "set"),
        ("trainer.num_train_epochs", "set"),
        ("model.architecture.upsample_factor", "set"),
        ("trainer.replacement_eval_steps", "set"),
        ("trainer.lambda_copy", "set"),
        # max_steps is the one no recipe writes.
        ("trainer.max_steps", "needs +"),
        ("trainer.decoder_lora_learning_rate", "needs +"),
    ]:
        assert statuses[path] == status
        try:
            compose_config(overrides=[*overrides, f"{path}=1"])
            composed = True
        except ConfigCompositionException:
            composed = False
        assert composed is (status == "set"), path


def test_list_params_groups_match_the_config_tree():
    from src.edit_regen.config.list_params import group_options

    groups = group_options()
    assert {"regen/text_profile_ctc", "profile_lm/smollm_135m"} <= set(groups["preset"])
    assert groups["trainer/regen"] == ["base"]
    # preset/ holds only nested families; they are options of preset, not groups.
    assert "preset/regen" not in groups
    assert "rank64" in groups["model/lora"]
    # Shared parents are not selectable options.
    assert "trainer" not in groups


def _saved_run(tmp_path, *, overrides):
    """Write a training run's resolved_config.yaml, as save_args writes it."""
    from omegaconf import OmegaConf

    from src.edit_regen.config import RESOLVED_CONFIG_FILENAME, config_to_dict

    run = compose_config(overrides=[*overrides, f"trainer.output_dir={tmp_path}"])
    OmegaConf.save(
        OmegaConf.create(config_to_dict(run)), tmp_path / RESOLVED_CONFIG_FILENAME
    )
    return run


def test_evaluation_rebuilds_the_model_from_the_run_it_scores(tmp_path):
    """The preset picks the benchmark; the run's own config picks the model."""
    from src.edit_regen.config import with_run_model_config

    _saved_run(
        tmp_path,
        overrides=[
            "preset=regen/text_profile_ctc",
            "model.architecture.upsample_factor=3",
            # The preset trains the dense decoder and names no LoRA group, so
            # this run adds one the composed preset cannot know about.
            "+model/lora=rank64",
            "model/trainable=loras_heads",
        ],
    )
    # The eval side composes the preset's defaults: the cache's factor of ten,
    # no LoRA group and the preset's trainables rather than the trained ones.
    composed = compose_config(
        config_name="evaluate",
        overrides=["preset=regen/text_profile_ctc", f"trainer.output_dir={tmp_path}"],
    )
    assert composed.model.architecture.upsample_factor == 10

    restored = with_run_model_config(composed, overrides=[])
    model_args, _, _ = args_from_config(restored)
    assert model_args.upsample_factor == 3
    assert "lora" not in composed.model
    assert restored.model.lora.rank == 64
    assert restored.model.lora.alpha == pytest.approx(64.0)
    assert list(restored.model.trainable.components) == [
        "loras",
        "copy_gate",
        "frame_expand",
    ]
    # Only the model moves: the evaluation and data sections stay the caller's.
    assert restored.evaluation.target_ckpt_path == composed.evaluation.target_ckpt_path
    assert restored.data.tasks == composed.data.tasks


def test_run_model_config_reads_a_snapshot_and_yields_to_the_command_line(tmp_path):
    from src.edit_regen.config import run_config_path, with_run_model_config

    _saved_run(
        tmp_path,
        overrides=["preset=regen/text_profile_ctc", "model.architecture.upsample_factor=10"],
    )
    # A snapshot lives one directory below the run's resolved config.
    snapshot = tmp_path / "best_validation"
    snapshot.mkdir()
    assert run_config_path(snapshot / "model.pth") == (
        tmp_path / "resolved_config.yaml"
    )

    composed = compose_config(
        config_name="evaluate",
        overrides=[
            "preset=regen/text_profile_ctc",
            f"evaluation.target_ckpt_path={snapshot / 'model.pth'}",
            "model.architecture.upsample_factor=3",
        ],
    )
    restored = with_run_model_config(
        composed, overrides=["model.architecture.upsample_factor=3"]
    )
    # Named on the command line, so it survives; everything else is the run's.
    assert restored.model.architecture.upsample_factor == 3
    assert restored.model.architecture.llm_name == "text_profile_conditioned_regen_qwen3"


def test_a_checkpoint_without_a_run_config_keeps_the_composed_preset(tmp_path):
    from src.edit_regen.config import with_run_model_config

    composed = compose_config(
        config_name="evaluate",
        overrides=["preset=regen/text_profile_ctc", f"trainer.output_dir={tmp_path}"],
    )
    restored = with_run_model_config(composed, overrides=[])
    assert restored.model == composed.model


def _leaf_values(payload, prefix=""):
    leaves = {}
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            leaves.update(_leaf_values(value, f"{path}."))
        else:
            leaves[path] = value
    return leaves


_DATA_GROUP = {"data.name", "data.tasks", "data.eval_tasks", "data.ip_eval_tasks"}
ABLATIONS = {
    "causal": {"model.architecture.attention_mode": "causal"},
    "frames3": {"model.architecture.upsample_factor": 3, **dict.fromkeys(_DATA_GROUP)},
    "frames5": {"model.architecture.upsample_factor": 5, **dict.fromkeys(_DATA_GROUP)},
    # Above 10 the factor-10 mixture fits as it is, so the data group stays.
    "frames30": {"model.architecture.upsample_factor": 30},
    "frames100": {"model.architecture.upsample_factor": 100},
    "left_to_right_ce": {"model.architecture.replacement_objective": "left_to_right_ce"},
    "unconditioned": {
        "model.architecture.name": "non_conditioned_regen",
        "model.architecture.llm_name": "non_conditioned_regen_qwen3",
        **dict.fromkeys(_DATA_GROUP),
    },
    "qwen3_4b": {
        "model.backbone.name": "qwen3_4b",
        "model.backbone.model_name_or_path": "Qwen/Qwen3-4B",
        "model.backbone.revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "trainer.per_device_train_batch_size": 2,
    },
    "qwen3_4b_full": {
        "model.backbone.name": "qwen3_4b",
        "model.backbone.model_name_or_path": "Qwen/Qwen3-4B",
        "model.backbone.revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "trainer.per_device_train_batch_size": 8,
    },
    **{
        f"loss_copy{str(copy).replace('.', 'p')}_edit{str(edit).replace('.', 'p')}": {
            "trainer.lambda_copy": copy,
            "trainer.lambda_edit": edit,
        }
        for copy, edit in [(1, 1), (0.1, 0.1), (0.5, 0.5), (2, 2), (5, 5), (10, 10),
                           (0.1, 0.5), (0.1, 5), (0.1, 10)]
    },
}


def test_the_ablation_presets_are_exactly_the_ones_documented():
    assert sorted(
        path.stem for path in (PRESET_DIR / "regen" / "ablation").glob("*.yaml")
    ) == sorted(ABLATIONS)


@pytest.mark.parametrize("ablation", sorted(ABLATIONS))
def test_each_ablation_changes_only_its_own_setting_of_ip_regen_lora(ablation):
    from src.edit_regen.config import config_to_dict

    base = _leaf_values(config_to_dict(compose_config(overrides=["preset=regen/ip_regen_lora"])))
    config = compose_config(overrides=[f"preset=regen/ablation/{ablation}"])
    variant = _leaf_values(config_to_dict(config))
    # The run name is the point of a preset of its own; everything it feeds
    # (W&B run, output directory) follows it.
    assert config.experiment_name == f"ip_regen_lora_{ablation}"
    renamed = {"experiment_name", "trainer.run_name", "trainer.output_dir"}
    changed = {
        path for path in set(base) | set(variant)
        if path not in renamed and base.get(path) != variant.get(path)
    }
    expected = {
        path for path, value in ABLATIONS[ablation].items()
        if value is None or base.get(path) != value
    }
    assert changed == expected
    for path, value in ABLATIONS[ablation].items():
        if value is not None:
            assert variant[path] == value
    # The loss weights are written out, so every run's resolved config says
    # what all three were.
    assert variant["trainer.lambda_token"] == 1.0
    args_from_config(config)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("model.architecture.attention_mode=sliding", "attention_mode"),
        ("model.architecture.replacement_objective=mse", "replacement_objective"),
    ],
)
def test_the_ablation_settings_refuse_unknown_values(override, message):
    with pytest.raises(ValueError, match=message):
        args_from_config(compose_config(overrides=[TEXT, override]))


def test_benchmaxx_is_ip_regen_lora_on_its_own_data_and_nothing_else():
    """Same recipe as ip_regen_lora; only the data group and the run name move."""
    from src.edit_regen.config import config_to_dict

    base = _leaf_values(config_to_dict(compose_config(overrides=["preset=regen/ip_regen_lora"])))
    config = compose_config(overrides=["preset=regen/benchmaxx"])
    variant = _leaf_values(config_to_dict(config))
    assert config.experiment_name == "benchmaxx"
    renamed = {"experiment_name", "trainer.run_name", "trainer.output_dir"}
    changed = {path for path in set(base) | set(variant)
               if path not in renamed and base.get(path) != variant.get(path)}
    assert changed == _DATA_GROUP | {"data.mixture"}
    _, data, _ = args_from_config(config)
    # Every benchmark of the run scores the mixture's types as edits.
    assert data.mixture == "benchmaxx"
    assert data.tasks == ["template_profile_multilingual_benchmaxx_train",
                          "template_profile_multilingual_benchmaxx_ip_train"]
    assert data.eval_tasks == ["template_profile_multilingual_benchmaxx_validation"]
    assert data.ip_eval_tasks == ["template_profile_multilingual_benchmaxx_ip_validation"]


def test_multiperson_is_ip_regen_lora_with_four_prefix_profiles_and_nothing_else():
    """Same recipe as ip_regen_lora; the data group, the prefix count and the name move."""
    from src.edit_regen.config import config_to_dict

    base = _leaf_values(config_to_dict(compose_config(overrides=["preset=regen/ip_regen_lora"])))
    config = compose_config(overrides=["preset=regen/multiperson"])
    variant = _leaf_values(config_to_dict(config))
    assert config.experiment_name == "multiperson"
    renamed = {"experiment_name", "trainer.run_name", "trainer.output_dir"}
    changed = {path for path in set(base) | set(variant)
               if path not in renamed and base.get(path) != variant.get(path)}
    assert changed == _DATA_GROUP | {"model.architecture.prefix_profiles"}
    model, data, _ = args_from_config(config)
    assert model.prefix_profiles == 4
    assert data.mixture == "v7"
    assert data.tasks == ["template_profile_multilingual_persons_train",
                          "template_profile_multilingual_persons_ip_train"]
    assert data.eval_tasks == ["template_profile_multilingual_persons_validation"]
    assert data.ip_eval_tasks == ["template_profile_multilingual_persons_ip_validation"]
    with pytest.raises(ValueError, match="prefix_profiles"):
        args_from_config(compose_config(overrides=[
            "preset=regen/multiperson", "model.architecture.prefix_profiles=0"]))


def test_multiperson_qwen3_4b_full_is_multiperson_on_the_4b_backbone():
    """The backbone, the rows per device and the validation cadence move; the data does not."""
    from src.edit_regen.config import config_to_dict

    base = _leaf_values(config_to_dict(compose_config(overrides=["preset=regen/multiperson"])))
    config = compose_config(overrides=["preset=regen/multiperson_qwen3_4b_full"])
    variant = _leaf_values(config_to_dict(config))
    assert config.experiment_name == "multiperson_qwen3_4b_full"
    renamed = {"experiment_name", "trainer.run_name", "trainer.output_dir"}
    changed = {path: variant.get(path) for path in set(base) | set(variant)
               if path not in renamed and base.get(path) != variant.get(path)}
    assert changed == {
        "model.backbone.name": "qwen3_4b",
        "model.backbone.model_name_or_path": "Qwen/Qwen3-4B",
        "model.backbone.revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "trainer.per_device_train_batch_size": 4,
        "trainer.replacement_eval_steps": 1000,
    }
    model, _, _ = args_from_config(config)
    assert model.prefix_profiles == 4


def test_evaluation_scores_a_run_under_the_mixture_it_trained_on(tmp_path):
    """A benchmaxx checkpoint's benchmarks call its new types edits, whatever preset."""
    from src.edit_regen.config import with_run_model_config

    _saved_run(tmp_path, overrides=["preset=regen/benchmaxx"])
    checkpoint = f"evaluation.target_ckpt_path={tmp_path / 'model.pth'}"
    composed = compose_config(
        config_name="evaluate", overrides=["preset=regen/ip_regen_lora", checkpoint])
    assert composed.data.mixture == "v7"
    assert with_run_model_config(composed, overrides=[]).data.mixture == "benchmaxx"
    # Named on the command line, it is the caller's.
    pinned = compose_config(config_name="evaluate", overrides=[
        "preset=regen/ip_regen_lora", checkpoint, "data.mixture=v7"])
    assert with_run_model_config(
        pinned, overrides=["data.mixture=v7"]).data.mixture == "v7"
    # A run that predates mixtures trained on v7's.
    older = tmp_path / "older"
    older.mkdir()
    _saved_run(older, overrides=["preset=regen/ip_regen_lora"])
    from omegaconf import OmegaConf
    saved = OmegaConf.load(older / "resolved_config.yaml")
    del saved.data["mixture"]
    OmegaConf.save(saved, older / "resolved_config.yaml")
    benchmaxx = compose_config(config_name="evaluate", overrides=[
        "preset=regen/benchmaxx", f"evaluation.target_ckpt_path={older / 'model.pth'}"])
    assert with_run_model_config(benchmaxx, overrides=[]).data.mixture == "v7"


def test_an_unknown_mixture_is_refused():
    with pytest.raises(ValueError, match="data.mixture"):
        args_from_config(compose_config(overrides=["preset=regen/benchmaxx",
                                                   "data.mixture=v9"]))
