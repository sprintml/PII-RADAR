import json
from pathlib import Path

import pytest

from src.edit_regen.config import (
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileVAEConfig,
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    args_from_config,
    compose_config,
    experiment_name,
    parse_args,
    profile_encoder_config_from_config,
    profile_projector_config_from_config,
    profile_vae_config_from_config,
    save_args,
)


# train.yaml has no default preset; tests of preset-independent behaviour pin
# the 10M-pool VAE reconstruction preset.
VAE = "preset=profile_reconstruction/vae"


def test_args_from_config_and_cli_precedence(tmp_path):
    config = compose_config(overrides=[VAE])
    model, data, training = args_from_config(config)
    assert model.model_name_or_path == "Qwen/Qwen3-0.6B"
    assert model.llm_name == "profile_encoding_qwen3"
    assert model.attn_implementation == "sdpa"
    assert data.tasks == ["ten_m_profiles_ours_train", "ten_m_profiles_mockaroo_train"]
    assert training.learning_rate == pytest.approx(1e-4)
    # A fraction of the run: trainer/profile/base warms up over the first 3%.
    assert training.warmup_steps == pytest.approx(0.03)
    assert training.gradient_accumulation_steps == 8
    assert training.trainer_class == "VAEProfileEncodingTrainer"
    assert training.vae_kl_beta_max == pytest.approx(0.001)
    assert training.train_sampling_strategy == "group_by_length"

    config = compose_config(
        overrides=[
            VAE,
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
    ["Trainer", "ReGenTrainer", "ProfileEncodingTrainer"],
)
def test_explicit_trainer_class_bypasses_automatic_inference(trainer_class):
    config = compose_config(overrides=[VAE, f"trainer.trainer_class={trainer_class}"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == trainer_class


def test_unknown_trainer_class_is_rejected():
    config = compose_config(overrides=[VAE, "trainer.trainer_class=UnknownTrainer"])
    with pytest.raises(ValueError, match="Unknown trainer_class"):
        args_from_config(config)


def test_automatic_trainer_class_uses_standard_trainer_for_non_regen_model():
    # The deterministic reconstruction recipe leaves trainer_class on `auto`.
    config = compose_config(
        overrides=[
            "preset=profile_reconstruction/autoencoder",
            "model.architecture.llm_name=qwen3",
        ]
    )
    _, _, training = args_from_config(config)
    assert training.trainer_class == "Trainer"


def test_orthogonal_groups_compose_on_top_of_a_preset():
    config = compose_config(
        overrides=[
            VAE,
            "data/profile_pairs=ten_m_smoke",
            "trainer.learning_rate=1e-5",
        ]
    )
    _, data, training = args_from_config(config)
    # The preset names its run explicitly; a data-group swap must not rename it.
    assert experiment_name(config) == (
        "profile_reconstruction_vae_modernbert_pretrained_bidirectional"
    )
    # The smoke group swaps in the 2,048-row tasks; the count is theirs.
    assert data.tasks == [
        "ten_m_profiles_ours_train_smoke",
        "ten_m_profiles_mockaroo_train_smoke",
    ]
    assert data.eval_num_samples == 256
    assert training.learning_rate == pytest.approx(1e-5)
    assert training.trainer_class == "VAEProfileEncodingTrainer"


def test_profile_encoder_config_is_typed_and_opt_in():
    # The DDIM presets carry no encoder or projector group of their own.
    ddim = compose_config(overrides=["preset=ddim/vae"])
    assert profile_encoder_config_from_config(ddim) is None
    assert profile_projector_config_from_config(ddim) is None

    config = compose_config(
        overrides=[
            VAE,
            "model/encoder=scratch",
            "model.encoder.depth=2",
            "model.encoder.hidden_dim=128",
            "model.encoder.num_attention_heads=4",
        ]
    )
    encoder_config = profile_encoder_config_from_config(config)
    assert encoder_config == ProfileEncoderConfig(
        hidden_dim=128,
        depth=2,
        num_attention_heads=4,
        max_position_embeddings=384,
        decoder_is_causal=True,
    )
    assert len(args_from_config(config)) == 3

    causal_config = compose_config(
        overrides=[
            VAE,
            "model/encoder=scratch",
            "model.encoder.decoder_is_causal=true",
        ]
    )
    assert profile_encoder_config_from_config(causal_config).decoder_is_causal is True


def test_profile_projector_config_and_profile_run_are_explicit():
    config = compose_config(
        overrides=[
            "preset=profile_reconstruction/autoencoder",
            "data/profile_pairs=ten_m_smoke",
            "model.projector.intermediate_dim=64",
        ]
    )

    projector_config = profile_projector_config_from_config(config)
    assert projector_config == ProfileProjectorConfig(intermediate_dim=64)
    model, data, training = args_from_config(config)
    assert model.llm_name == "profile_encoding_qwen3"
    assert data.tasks == [
        "ten_m_profiles_ours_train_smoke",
        "ten_m_profiles_mockaroo_train_smoke",
    ]
    assert training.trainer_class == "ProfileEncodingTrainer"


@pytest.mark.parametrize(
    "preset", ["profile_reconstruction/autoencoder", "profile_reconstruction/vae"]
)
def test_windowed_mean_profile_config_composes(preset):
    config = compose_config(
        overrides=[
            f"preset={preset}",
            "model.encoder.pooling=windowed_mean",
            "+trainer.use_cpu=true",
        ]
    )
    encoder = profile_encoder_config_from_config(config)
    assert encoder.kind == "modernbert"
    assert encoder.pooling == "windowed_mean"
    args_from_config(config)


@pytest.mark.parametrize("pooling", ["unknown", "attention"])
def test_incompatible_modernbert_pooling_config_is_rejected(pooling):
    preset = "profile_reconstruction/autoencoder"
    config = compose_config(
        overrides=[f"preset={preset}", f"model.encoder.pooling={pooling}"]
    )
    with pytest.raises(ValueError, match="pooling must be"):
        profile_encoder_config_from_config(config)


def test_profile_encoder_config_rejects_unknown_and_invalid_values():
    with pytest.raises(ValueError, match="Unknown model.encoder keys"):
        profile_encoder_config_from_config(
            {"model": {"encoder": {"unknown_setting": 1}}}
        )

    with pytest.raises(ValueError, match="Unknown model.projector keys"):
        profile_projector_config_from_config(
            {"model": {"projector": {"unknown_setting": 1}}}
        )

    with pytest.raises(ValueError, match="positive finite"):
        profile_projector_config_from_config(
            {"model": {"projector": {"alpha_init": 0.0}}}
        )

    with pytest.raises(ValueError, match="must be divisible"):
        profile_encoder_config_from_config(
            {
                "model": {
                    "encoder": {
                        "hidden_dim": 10,
                        "num_attention_heads": 3,
                    }
                }
            }
        )

    with pytest.raises(ValueError, match="decoder_is_causal must be a boolean"):
        profile_encoder_config_from_config(
            {"model": {"encoder": {"decoder_is_causal": "yes"}}}
        )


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
    # global_train_batch_size=256 over 8 ranks of 32 needs no accumulation.
    monkeypatch.setenv("WORLD_SIZE", "8")
    config = compose_config(
        overrides=[
            VAE,
            f"trainer.output_dir={tmp_path}",
            "trainer.report_to=none",
        ]
    )
    _, _, training = args_from_config(config)
    assert training.gradient_accumulation_steps == 1

    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="must be divisible"):
        args_from_config(config)


def test_bidirectional_deterministic_and_vae_reconstruction_stacks():
    deterministic = compose_config(
        overrides=["preset=profile_reconstruction/autoencoder"]
    )
    assert profile_encoder_config_from_config(deterministic).decoder_is_causal is False
    assert profile_vae_config_from_config(deterministic) is None

    fresh = compose_config(
        overrides=["preset=profile_reconstruction/vae"]
    )
    model, _, training = args_from_config(fresh)
    assert profile_encoder_config_from_config(fresh).decoder_is_causal is False
    assert profile_vae_config_from_config(fresh) == ProfileVAEConfig()
    assert model.initialization_ckpt_path is None
    assert training.trainer_class == "VAEProfileEncodingTrainer"
    assert training.vae_kl_warmup_ratio == pytest.approx(0.2)
    assert training.vae_kl_beta_max == pytest.approx(0.001)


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
        ("hidden_dim=64", "model.encoder.hidden_dim"),
    ],
)
def test_root_level_override_is_rejected_with_the_right_path(override, expected_path):
    config = compose_config(
        overrides=["preset=profile_reconstruction/vae", f"+{override}"]
    )
    with pytest.raises(ValueError) as error:
        args_from_config(config)
    message = str(error.value)
    assert override.split("=")[0] in message
    assert expected_path in message


def test_component_configs_are_none_when_the_preset_omits_them():
    from src.edit_regen.config import component_configs_from_config

    ddim = component_configs_from_config(compose_config(overrides=["preset=ddim/vae"]))
    assert set(ddim) == {
        "profile_encoder_config",
        "profile_projector_config",
        "profile_vae_config",
        "profile_ddim_config",
        "decoder_lora_config",
        "trainable_components_config",
    }
    assert ddim["profile_ddim_config"] is not None
    assert all(
        value is None for key, value in ddim.items() if key != "profile_ddim_config"
    )

    vae = component_configs_from_config(
        compose_config(overrides=["preset=profile_reconstruction/vae"])
    )
    assert vae["profile_vae_config"] == ProfileVAEConfig()
    assert vae["decoder_lora_config"].rank == 64
    assert vae["profile_ddim_config"] is None

    # The text-conditioned ReGen keeps only the decoder groups, and trains the
    # dense decoder, so it carries no LoRA group at all; the warmup keeps one.
    text = component_configs_from_config(
        compose_config(overrides=["preset=regen/text_profile_ctc"]))
    assert text["decoder_lora_config"] is None
    assert text["profile_encoder_config"] is None and text["profile_projector_config"] is None
    warmup = component_configs_from_config(
        compose_config(overrides=["preset=regen/replacement_warmup"]))
    assert warmup["decoder_lora_config"].rank == 64
    assert text["trainable_components_config"] is not None
    assert all(
        value is None
        for key, value in text.items()
        if key not in {"decoder_lora_config", "trainable_components_config"}
    )


def test_list_params_marks_exactly_the_keys_needing_a_plus():
    from hydra.errors import ConfigCompositionException

    from src.edit_regen.config import config_to_dict
    from src.edit_regen.config.list_params import rows

    overrides = ["preset=regen/replacement_warmup"]
    payload = config_to_dict(compose_config(overrides=overrides))
    listed, unselected = rows(payload)
    assert "model.ddim" in unselected
    statuses = {path: status for path, _, _, status in listed}
    assert statuses["trainer.learning_rate"] == "set"
    assert statuses["trainer.max_steps"] == "needs +"

    # A bare override must compose for every "set" key and fail for every
    # "needs +" key, otherwise the listing is lying.
    for path, status in [
        ("trainer.learning_rate", "set"),
        ("trainer.num_train_epochs", "set"),
        ("model.lora.rank", "set"),
        ("model.architecture.upsample_factor", "set"),
        ("trainer.replacement_eval_steps", "set"),
        ("trainer.replacement_validation", "set"),
        # The warmup recipe names the inventories, so they are set under this
        # preset; max_steps and the canvas cap are the ones no preset selects.
        ("trainer.replacement_format_inventories", "set"),
        ("trainer.max_steps", "needs +"),
        ("data.canvas_max_length", "needs +"),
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
    assert {"regen/text_profile_ctc", "ddim/vae"} <= set(groups["preset"])
    assert groups["trainer/regen"] == ["base", "replacement_warmup"]
    # preset/ holds only nested families; they are options of preset, not groups.
    assert "preset/regen" not in groups
    assert "scratch" in groups["model/encoder"]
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
