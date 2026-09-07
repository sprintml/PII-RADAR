import json
from pathlib import Path

import pytest

from src.edit_regen.config import (
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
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
    profile_qformer_config_from_config,
    profile_vae_config_from_config,
    save_args,
)


def test_args_from_config_and_cli_precedence(tmp_path):
    config = compose_config()
    model, data, training = args_from_config(config)
    assert model.model_name_or_path == "Qwen/Qwen3-0.6B"
    assert model.llm_name == "regen_qwen3"
    assert model.attn_implementation == "sdpa"
    assert data.tasks == ["privasis_english_templates_on_the_fly"]
    assert training.learning_rate == pytest.approx(1e-4)
    assert training.warmup_steps == pytest.approx(0.03)
    assert training.gradient_accumulation_steps == 4
    assert training.trainer_class == "ReGenTrainer"
    assert training.vae_kl_beta_max == pytest.approx(0.001)
    assert training.train_sampling_strategy == "group_by_length"

    config = compose_config(
        overrides=[
            f"trainer.output_dir={tmp_path}",
            "trainer.learning_rate=0.5",
            "data.num_samples=512",
            "trainer.report_to=none",
        ]
    )
    _, data, training = parse_args(config, save_config=False)
    assert training.learning_rate == pytest.approx(0.5)
    assert data.num_samples == 512
    assert training.output_dir == str(tmp_path)


@pytest.mark.parametrize(
    "trainer_class",
    ["Trainer", "ReGenTrainer", "ProfileEncodingTrainer"],
)
def test_explicit_trainer_class_bypasses_automatic_inference(trainer_class):
    config = compose_config(overrides=[f"trainer.trainer_class={trainer_class}"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == trainer_class


def test_unknown_trainer_class_is_rejected():
    config = compose_config(overrides=["trainer.trainer_class=UnknownTrainer"])
    with pytest.raises(ValueError, match="Unknown trainer_class"):
        args_from_config(config)


def test_automatic_trainer_class_uses_standard_trainer_for_non_regen_model():
    config = compose_config(overrides=["model.architecture.llm_name=qwen3"])
    _, _, training = args_from_config(config)
    assert training.trainer_class == "Trainer"


def test_orthogonal_groups_replace_named_experiment_files():
    config = compose_config(
        overrides=[
            "trainer/regen=low_lr",
            "data/synthetic=smoke",
        ]
    )
    _, data, training = args_from_config(config)
    assert experiment_name(config) == "regen__qwen3_0_6b__privasis_smoke__low_lr"
    assert data.num_samples == 512
    assert training.learning_rate == pytest.approx(1e-5)
    assert training.lambda_copy == pytest.approx(0.1)


def test_dataset_precompute_commands_compose_from_dataset_directories():
    synthetic = compose_config(
        config_name="data/synthetic/precompute",
        overrides=[
            "data/synthetic=smoke",
            "precompute.workers=2",
        ],
    )
    model, data, _ = args_from_config(synthetic)
    assert model.llm_name == "regen_qwen3"
    assert data.tasks == ["privasis_english_templates_on_the_fly"]
    assert data.num_samples == 512
    assert synthetic.precompute.workers == 2
    assert synthetic.precompute.profile_batch_size == 64

    profiles = compose_config(
        config_name="data/profiles/precompute",
        overrides=["precompute_profiles.workers=3"],
    )
    model, data, _ = args_from_config(profiles)
    assert model.llm_name == "profile_encoding_qwen3"
    assert data.tasks == ["privasis_zero_profiles_train"]
    assert profiles.precompute_profiles.workers == 3
    assert profiles.precompute_profiles.map_batch_size == 512


def test_profile_encoder_config_is_typed_and_opt_in():
    assert profile_encoder_config_from_config(compose_config()) is None
    assert profile_projector_config_from_config(compose_config()) is None

    config = compose_config(
        overrides=[
            "+model/encoder=scratch",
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
            "+model/encoder=scratch",
            "model.encoder.decoder_is_causal=true",
        ]
    )
    assert profile_encoder_config_from_config(causal_config).decoder_is_causal is True


def test_profile_projector_config_and_profile_run_are_explicit():
    config = compose_config(
        overrides=[
            "model/architecture=profile_encoding_qwen3",
            "+data/profiles=smoke",
            "+model/encoder=scratch",
            "+model/projector=base",
            "model.projector.intermediate_dim=64",
        ]
    )

    projector_config = profile_projector_config_from_config(config)
    assert projector_config == ProfileProjectorConfig(intermediate_dim=64)
    model, data, training = args_from_config(config)
    assert model.llm_name == "profile_encoding_qwen3"
    assert data.tasks == ["privasis_zero_profiles_train"]
    assert training.trainer_class == "ProfileEncodingTrainer"


@pytest.mark.parametrize(
    "stack",
    [
        "profile_reconstruction/vae_qformer",
        "profile_reconstruction/vae_qformer_warm_start",
    ],
)
def test_qformer_profile_stacks_compose_with_k4(stack):
    config = compose_config(overrides=[f"preset={stack}"])

    assert profile_encoder_config_from_config(config).kind == "modernbert_qformer"
    assert profile_qformer_config_from_config(config) == ProfileQFormerConfig(
        num_query_tokens=4,
        num_attention_heads=1,
        intermediate_dim=768,
        dropout=0.0,
        layer_norm_eps=1e-5,
    )
    _, data, training = args_from_config(config)
    assert data.num_samples is None
    assert training.trainer_class == "VAEProfileEncodingTrainer"


@pytest.mark.parametrize(
    "preset", ["profile_reconstruction/modernbert", "profile_reconstruction/vae"]
)
def test_windowed_mean_profile_config_composes_without_qformer(preset):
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
    assert profile_qformer_config_from_config(config) is None
    args_from_config(config)


@pytest.mark.parametrize(
    "preset, pooling",
    [
        ("profile_reconstruction/modernbert", "unknown"),
        ("profile_reconstruction/modernbert", "qformer"),
        ("profile_reconstruction/modernbert_qformer", "windowed_mean"),
    ],
)
def test_incompatible_modernbert_pooling_config_is_rejected(preset, pooling):
    config = compose_config(
        overrides=[f"preset={preset}", f"model.encoder.pooling={pooling}"]
    )
    with pytest.raises(ValueError, match="pooling must be"):
        profile_encoder_config_from_config(config)


def test_profile_stacks_select_profile_specific_recipes():
    full = compose_config(overrides=["preset=profile_encoding"])
    model, data, training = args_from_config(full)
    assert experiment_name(full) == (
        "profile_encoding__qwen3_0_6b__privasis_profiles__base"
    )
    assert model.llm_name == "profile_encoding_qwen3"
    assert data.num_samples is None
    assert training.num_train_epochs == 1
    assert training.max_steps == -1
    assert training.learning_rate == pytest.approx(1e-4)
    assert training.global_train_batch_size == 128
    assert training.prediction_logging_steps is None

    overfit = compose_config(overrides=["preset=profile_encoding_overfit"])
    model, data, training = args_from_config(overfit)
    assert experiment_name(overfit) == "profile_encoding_overfit_512"
    assert model.llm_name == "profile_encoding_qwen3"
    assert data.num_samples == 512
    assert training.max_steps == 500
    assert training.learning_rate == pytest.approx(1e-3)
    assert training.global_train_batch_size == 512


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
    monkeypatch.setenv("WORLD_SIZE", "4")
    config = compose_config(
        overrides=[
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
        overrides=["preset=profile_reconstruction/modernbert"]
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

    warm = compose_config(
        overrides=["preset=profile_reconstruction/vae_warm_start"]
    )
    model, _, training = args_from_config(warm)
    assert model.initialization_ckpt_path.endswith(
        "modernbert_pretrained_qwen_bidi_lora_full_10ep/model.pth"
    )
    assert warm.model.lora.rank == 8
    assert training.posterior_learning_rate == pytest.approx(1e-4)


def test_format_verify_preset_inherits_vae_and_accepts_explicit_weights():
    config = compose_config(
        overrides=["preset=profile_reconstruction/vae_format_verify"]
    )
    _, data, training = args_from_config(config)
    assert training.trainer_class == "VAEFormatVerifyTrainer"
    assert profile_vae_config_from_config(config) == ProfileVAEConfig()
    assert profile_encoder_config_from_config(config).decoder_is_causal is False
    assert data.tasks == ["ten_m_profiles_ours_train", "ten_m_profiles_mockaroo_train"]
    assert training.vae_kl_warmup_ratio == pytest.approx(0.2)
    assert training.vae_kl_beta_max == pytest.approx(0.001)
    assert training.format_margin == pytest.approx(1.0)
    assert training.format_loss_weight == pytest.approx(0.1)

    overridden = compose_config(
        overrides=[
            "preset=profile_reconstruction/vae_format_verify",
            "trainer.vae_kl_beta_max=0.5",
            "trainer.format_margin=0.25",
            "trainer.format_loss_weight=0.0",
        ]
    )
    _, _, training = args_from_config(overridden)
    assert training.vae_kl_beta_max == pytest.approx(0.5)
    assert training.format_margin == pytest.approx(0.25)
    assert training.format_loss_weight == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("format_margin", "0"),
        ("format_margin", "-1"),
        ("format_margin", "nan"),
        ("format_margin", "inf"),
        ("format_loss_weight", "-0.1"),
        ("format_loss_weight", "nan"),
        ("format_loss_weight", "inf"),
    ],
)
def test_format_verify_weights_reject_invalid_values(setting, value):
    config = compose_config(
        overrides=[
            "preset=profile_reconstruction/vae_format_verify",
            f"trainer.{setting}={value}",
        ]
    )
    with pytest.raises(ValueError, match=setting):
        args_from_config(config)


def test_sampled_canvas_vae_stack_trains_a_fresh_qformer_on_a_448_canvas():
    config = compose_config(
        overrides=["preset=profile_reconstruction/vae_qformer_sample_canvas"]
    )
    model, data, training = args_from_config(config)

    assert training.trainer_class == "VAEProfileEncodingTrainer"
    assert profile_vae_config_from_config(config) == ProfileVAEConfig()
    assert profile_qformer_config_from_config(config) is not None
    # From scratch: neither a warm-start import nor a resumed VAE checkpoint.
    assert model.initialization_ckpt_path is None
    assert model.pretrained_ckpt_path is None
    # Wide enough for the 10M pool's longest profile (402 Qwen tokens).
    assert data.canvas_max_length == 448
    assert data.canvas_padding_multiple == 8
    assert data.full_canvas_probability == pytest.approx(0.15)
    assert data.num_samples is None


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
        ("num_samples=10", "data.num_samples"),
        ("lerning_rate=1e-5", "trainer.learning_rate"),
        ("hidden_dim=64", "model.encoder.hidden_dim"),
    ],
)
def test_root_level_override_is_rejected_with_the_right_path(override, expected_path):
    config = compose_config(overrides=["preset=profile_encoding", f"+{override}"])
    with pytest.raises(ValueError) as error:
        args_from_config(config)
    message = str(error.value)
    assert override.split("=")[0] in message
    assert expected_path in message


def test_component_configs_are_none_when_the_preset_omits_them():
    from src.edit_regen.config import component_configs_from_config

    regen = component_configs_from_config(compose_config(overrides=["preset=regen"]))
    assert set(regen) == {
        "profile_encoder_config",
        "profile_qformer_config",
        "profile_projector_config",
        "profile_vae_config",
        "profile_ddim_config",
        "decoder_lora_config",
        "trainable_components_config",
    }
    assert all(value is None for value in regen.values())

    qformer = component_configs_from_config(
        compose_config(overrides=["preset=profile_reconstruction/vae_qformer"])
    )
    assert qformer["profile_qformer_config"] == ProfileQFormerConfig(num_query_tokens=4)
    assert qformer["decoder_lora_config"].rank == 8
    assert qformer["profile_ddim_config"] is None


def test_list_params_marks_exactly_the_keys_needing_a_plus():
    from hydra.errors import ConfigCompositionException

    from src.edit_regen.config import config_to_dict
    from src.edit_regen.config.list_params import rows

    overrides = ["preset=profile_reconstruction/vae_qformer"]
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
        ("model.qformer.num_query_tokens", "set"),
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
    assert "profile_reconstruction/vae_qformer" in groups["preset"]
    assert groups["trainer/regen"] == ["base", "low_lr"]
    assert "scratch" in groups["model/encoder"]
    # Shared parents are not selectable options.
    assert "trainer" not in groups
