import json
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileDDIMConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    TextTrainingArguments,
)
from src.edit_regen.models import ProfileEncoderDecoder
from src.edit_regen.models.checkpoints import load_model_checkpoint, save_model_checkpoint
from src.edit_regen.models.deterministic_profile_ddim import DeterministicProfileDDIM
from src.edit_regen.trainer.deterministic_profile_ddim import DeterministicProfileDDIMTrainer
from src.edit_regen.trainer.vae_profile_ddim import VAEProfileDDIMTrainer
from tests.test_profile_encoder_decoder import _modern_vae_model
from tests.test_vae_profile_ddim import _model as _vae_model


class _Encoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.output_dim = width
        self.output_slots = 1
        self.embedding = nn.Embedding(32, width)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.embedding(input_ids).float()
        mask = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        weights = mask.unsqueeze(-1).float()
        return ((hidden * weights).sum(1) / weights.sum(1)).unsqueeze(1)


def _config():
    return ProfileDDIMConfig(
        latent_dim=4,
        model_width=16,
        depth=2,
        timestep_embedding_dim=8,
        layout_fields=20,
        diffusion_steps=20,
        ddim_sampling_steps=5,
    )


def _model():
    config = _config()
    return DeterministicProfileDDIM(
        _Encoder(config.latent_dim),
        config,
        source_checkpoint_path="source/model.pth",
        source_checkpoint_sha256="a" * 64,
        source_component_hashes={"encoder": "b" * 64},
        source_metadata={
            "encoder_repository": "test/encoder",
            "encoder_revision": "revision",
        },
    )


def _conditions(batch=2):
    counts = torch.zeros(batch, 20, dtype=torch.long)
    counts[:, :2] = torch.tensor([2, 3])
    return counts, torch.full((batch,), 17, dtype=torch.long)


def _modern_deterministic_model(pooling="mean"):
    decoder = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=4,
            max_position_embeddings=16,
            use_cache=False,
            tie_word_embeddings=True,
        )
    )
    encoder_model = ModernBertModel(
        ModernBertConfig(
            vocab_size=64,
            hidden_size=768,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=12,
            max_position_embeddings=32,
            local_attention=8,
            layer_types=["full_attention", "sliding_attention"],
            classifier_pooling="mean",
            pad_token_id=0,
            cls_token_id=1,
            sep_token_id=2,
        )
    )
    return ProfileEncoderDecoder(
        decoder=decoder,
        encoder_config=ProfileEncoderConfig(
            kind="modernbert",
            hidden_dim=768,
            depth=22,
            num_attention_heads=12,
            feedforward_dim=1152,
            dropout=0.0,
            max_position_embeddings=8192,
            pretrained=False,
            pooling=pooling,
        ),
        projector_config=ProfileProjectorConfig(intermediate_dim=10),
        encoder_model=encoder_model,
        decoder_lora_config=DecoderLoRAConfig(),
        base_model_name_or_path="tiny-qwen",
        tokenizer_fingerprint="fingerprint",
        profile_serialization="plain-key-value-v1",
    )


def _modern_ddim_config():
    return ProfileDDIMConfig(
        latent_dim=768,
        latent_slots=1,
        model_width=16,
        depth=1,
        timestep_embedding_dim=8,
        layout_fields=20,
        diffusion_steps=20,
        ddim_sampling_steps=5,
    )


def _fresh_modernbert_encoder():
    return ModernBertModel(
        ModernBertConfig(
            vocab_size=64,
            hidden_size=768,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=12,
            max_position_embeddings=32,
            local_attention=8,
            layer_types=["full_attention", "sliding_attention"],
            classifier_pooling="mean",
            pad_token_id=0,
            cls_token_id=1,
            sep_token_id=2,
        )
    )


def test_target_is_exact_frozen_encoder_output_and_padding_invariant():
    model = _model()
    model.train()
    ids = torch.tensor([[1, 2], [1, 2]])
    padded = torch.tensor([[1, 2, 0], [1, 2, 9]])
    masks = torch.tensor([[1, 1, 0], [1, 1, 0]])
    expected = model.encoder(ids).float()
    target = model.encode_target(padded, masks)
    assert torch.equal(target, expected)
    assert not target.requires_grad
    assert target.grad_fn is None
    assert not model.encoder.training


def test_v_target_and_forward_diffusion_identity():
    model = _model()
    for parameter in model.denoiser.parameters():
        parameter.data.zero_()
    target = torch.arange(8, dtype=torch.float32).view(2, 1, 4) / 10
    noise = torch.flip(target, dims=(2,))
    timesteps = torch.tensor([0, 19])
    counts, lengths = _conditions()
    output = model.diffusion_loss(
        target, counts, lengths, timesteps=timesteps, noise=noise
    )
    alpha = model.alpha_bars[timesteps].view(2, 1, 1)
    expected_noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
    expected_velocity = alpha.sqrt() * noise - (1 - alpha).sqrt() * target
    assert torch.allclose(output.noisy_latent, expected_noisy)
    assert torch.allclose(output.target_velocity, expected_velocity)
    assert torch.allclose(
        output.per_example_loss, expected_velocity.square().mean(dim=(1, 2))
    )


def test_eta_zero_sampling_is_deterministic_and_condition_sensitive():
    torch.manual_seed(7)
    model = _model().eval()
    counts, lengths = _conditions()
    noise = torch.randn(2, 1, 4)
    first = model.sample(counts, lengths, initial_noise=noise)
    second = model.sample(counts, lengths, initial_noise=noise)
    changed = counts.clone()
    changed[:, 4] = 5
    conditioned = model.sample(changed, lengths, initial_noise=noise)
    assert torch.equal(first, second)
    assert not torch.equal(first, conditioned)


def test_ddim_checkpoint_round_trip_and_source_binding(tmp_path: Path):
    model = _model()
    checkpoint = save_model_checkpoint(model, tmp_path)
    restored = _model()
    load_model_checkpoint(restored, checkpoint)
    assert set(model.checkpoint_state_dict()) == set(restored.checkpoint_state_dict())
    for name, value in model.checkpoint_state_dict().items():
        assert torch.equal(value, restored.checkpoint_state_dict()[name])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["source_checkpoint_sha256"] = "d" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="metadata does not match"):
        load_model_checkpoint(_model(), checkpoint)


def test_from_deterministic_checkpoint_rejects_variational_source(tmp_path: Path):
    source = _modern_vae_model(qformer=False)
    checkpoint = save_model_checkpoint(source, tmp_path)
    with pytest.raises(ValueError, match="not a supported deterministic"):
        DeterministicProfileDDIM.from_deterministic_checkpoint(
            encoder_model=_fresh_modernbert_encoder(),
            encoder_config=ProfileEncoderConfig(
                kind="modernbert",
                hidden_dim=768,
                depth=22,
                num_attention_heads=12,
                feedforward_dim=1152,
                dropout=0.0,
                max_position_embeddings=8192,
                pretrained=False,
                pooling="mean",
            ),
            ddim_config=_modern_ddim_config(),
            checkpoint_path=checkpoint,
        )


def test_from_deterministic_checkpoint_restores_frozen_encoder(tmp_path: Path):
    source = _modern_deterministic_model()
    checkpoint = save_model_checkpoint(source, tmp_path)
    ddim_config = _modern_ddim_config()
    model = DeterministicProfileDDIM.from_deterministic_checkpoint(
        encoder_model=_fresh_modernbert_encoder(),
        encoder_config=ProfileEncoderConfig(
            kind="modernbert",
            hidden_dim=768,
            depth=22,
            num_attention_heads=12,
            feedforward_dim=1152,
            dropout=0.0,
            max_position_embeddings=8192,
            pretrained=False,
            pooling="mean",
        ),
        ddim_config=ddim_config,
        checkpoint_path=checkpoint,
    )
    model.assert_frozen_source()
    for parameter in model.encoder.parameters():
        assert not parameter.requires_grad
    for name, value in source.encoder.state_dict().items():
        torch.testing.assert_close(model.encoder.state_dict()[name], value)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["metadata"]["component_hashes"]["encoder"] = "0" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="component hash is invalid"):
        DeterministicProfileDDIM.from_deterministic_checkpoint(
            encoder_model=_fresh_modernbert_encoder(),
            encoder_config=ProfileEncoderConfig(
                kind="modernbert",
                hidden_dim=768,
                depth=22,
                num_attention_heads=12,
                feedforward_dim=1152,
                dropout=0.0,
                max_position_embeddings=8192,
                pretrained=False,
                pooling="mean",
            ),
            ddim_config=ddim_config,
            checkpoint_path=checkpoint,
        )


def test_deterministic_trainer_rejects_vae_adapter(tmp_path: Path):
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    with pytest.raises(TypeError, match="requires DeterministicProfileDDIM"):
        DeterministicProfileDDIMTrainer(model=_vae_model(), args=args)


def test_trainer_optimizer_history_and_atomic_summary(tmp_path: Path):
    model = _model()
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    trainer = DeterministicProfileDDIMTrainer(model=model, args=args)
    optimizer = trainer.create_optimizer()
    assert [group["name"] for group in optimizer.param_groups] == ["ddim"]
    trainer.state.global_step = 3
    trainer.log({"loss": 1.25, "grad_norm": 2.0, "learning_rate": 1e-4})
    history = tmp_path / "ddim_training_history.jsonl"
    assert json.loads(history.read_text().splitlines()[-1])["step"] == 3
    checkpoint = save_model_checkpoint(model, tmp_path)
    summary = trainer.finalize_training_artifacts(checkpoint)
    payload = json.loads(summary.read_text())
    assert payload["source_bindings"]["deterministic_checkpoint_sha256"] == "a" * 64
    assert payload["source_bindings"]["encoder_sha256"] == "b" * 64
    assert "posterior_sha256" not in payload["source_bindings"]
    assert payload["ddim_parameter_count"] > 0
    assert payload["final_checkpoint_sha256"]
    trainer.accelerator.end_training()


def test_vae_trainer_rejects_deterministic_adapter(tmp_path: Path):
    model = _model()
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    with pytest.raises(TypeError, match="requires VAEProfileDDIM"):
        VAEProfileDDIMTrainer(model=model, args=args)


def test_monitor_is_not_yet_supported(tmp_path: Path):
    model = _model()
    args = TextTrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        per_device_train_batch_size=1,
    )
    trainer = DeterministicProfileDDIMTrainer(model=model, args=args)
    with pytest.raises(NotImplementedError, match="does not yet support"):
        trainer._run_rank_zero_monitor(1)
    trainer.accelerator.end_training()
