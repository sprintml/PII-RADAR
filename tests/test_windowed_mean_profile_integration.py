from dataclasses import replace

import pytest
import torch

from src.edit_regen.config import DecoderLoRAConfig, TrainableComponentsConfig
from src.edit_regen.models import VariationalProfileEncoderDecoder
from src.edit_regen.models.checkpoints import load_model_checkpoint, save_model_checkpoint
from src.edit_regen.models.deterministic_profile_ddim import DeterministicProfileDDIM
from src.edit_regen.models.regen import ProfileConditionedQwen3RegenLM
from src.edit_regen.models.vae_profile_ddim import VAEProfileDDIM
from tests.test_deterministic_profile_ddim import (
    _fresh_modernbert_encoder,
    _modern_ddim_config,
    _modern_deterministic_model,
)
from tests.test_profile_conditioned_regen import _qwen_config
from tests.test_profile_encoder_decoder import _modern_vae_model


@pytest.fixture(
    params=[_modern_deterministic_model, _modern_vae_model],
    ids=["deterministic", "vae"],
)
def source_factory(request):
    return request.param


def test_windowed_mean_reconstruction_and_checkpoint(tmp_path, source_factory):
    torch.manual_seed(59)
    model = source_factory(pooling="windowed_mean").eval()
    ids = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 2, 0, 0]])
    mask = ids != 0
    labels = ids.masked_fill(~mask, -100)

    encoded = model.encode(ids, mask)
    projected = model.project(encoded)
    decoded = model.decode(projected, mask.sum(dim=1))
    output = model(ids, mask, labels=labels)
    assert encoded.shape == (2, 4, 768)
    assert projected.shape == (2, 4, model.embedding_dim)
    assert decoded.prefix_length == 4
    assert decoded.target_logits.shape == (2, 5, 32)
    torch.testing.assert_close(decoded.target_logits, decoded.logits[:, 3:8])
    assert torch.isfinite(output.loss)
    if isinstance(model, VariationalProfileEncoderDecoder):
        assert output.posterior_mean.shape == (2, 4, 768)
        assert output.posterior_log_variance.shape == (2, 4, 768)
    output.loss.backward()
    assert any(parameter.grad is not None for parameter in model.projector.parameters())
    assert model.encoder.model.get_input_embeddings().weight.grad is not None

    checkpoint = save_model_checkpoint(model, tmp_path)
    metadata = model.checkpoint_metadata()
    assert metadata["encoder_pooling"] == "windowed_mean"
    assert metadata["encoder_topology"]["output_slots"] == 4
    torch.manual_seed(59)
    restored = source_factory(pooling="windowed_mean").eval()
    load_model_checkpoint(restored, checkpoint)
    with torch.no_grad():
        torch.testing.assert_close(restored(ids, mask, labels=labels).logits, output.logits)
    with pytest.raises(ValueError, match="metadata does not match"):
        load_model_checkpoint(source_factory(), checkpoint)


@pytest.mark.parametrize(
    "pooling, legacy", [("windowed_mean", False), ("mean", False), ("mean", True)]
)
def test_ddim_restores_source_pooling(tmp_path, source_factory, pooling, legacy):
    source = source_factory(pooling=pooling).eval()
    checkpoint = save_model_checkpoint(source, tmp_path)
    if legacy:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        del payload["metadata"]["encoder_pooling"]
        torch.save(payload, checkpoint)
    is_vae = isinstance(source, VariationalProfileEncoderDecoder)
    loader = (
        VAEProfileDDIM.from_vae_checkpoint
        if is_vae
        else DeterministicProfileDDIM.from_deterministic_checkpoint
    )
    # The source metadata must win over a conflicting caller pooling choice.
    encoder_config = replace(
        source.encoder.config,
        pooling="mean" if pooling == "windowed_mean" else "windowed_mean",
    )
    ddim_config = replace(_modern_ddim_config(), latent_slots=source.output_slots)
    model = loader(
        encoder_model=_fresh_modernbert_encoder(),
        encoder_config=encoder_config,
        ddim_config=ddim_config,
        checkpoint_path=checkpoint,
    )
    assert model.encoder.config.pooling == pooling
    assert model.encoder.output_slots == source.output_slots
    model.assert_frozen_source()
    ids = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 2, 0, 0]])
    mask = ids != 0
    with torch.no_grad():
        expected = (
            source.encode_posterior(ids, mask).mean if is_vae else source.encode(ids, mask)
        )
        torch.testing.assert_close(model.encode_target(ids, mask), expected)

    with pytest.raises(ValueError, match="slot count does not match"):
        loader(
            encoder_model=_fresh_modernbert_encoder(),
            encoder_config=encoder_config,
            ddim_config=replace(
                ddim_config, latent_slots=1 if source.output_slots == 4 else 4
            ),
            checkpoint_path=checkpoint,
        )


def test_windowed_mean_profile_conditioning_preserves_story_alignment():
    source = _modern_deterministic_model(pooling="windowed_mean")
    model = ProfileConditionedQwen3RegenLM(_qwen_config()).eval()
    model.attach_profile_conditioning(
        encoder_model=source.encoder.model,
        encoder_config=source.encoder.config,
        projector_config=source.projector.config,
        decoder_lora_config=DecoderLoRAConfig(rank=8),
        trainable_config=TrainableComponentsConfig(components=("loras", "copy_gate")),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="fingerprint",
        encoder_tokenizer_fingerprint="encoder-fingerprint",
        slot_token_id=0,
    )
    model.eval()
    story = torch.tensor([[2, 3, 4]])
    ids = torch.tensor([[1, 4, 5, 6, 2]])
    with torch.no_grad():
        encoded = model.forward_backbone(input_ids=story, encoder_input_ids=ids)
        explicit = model.forward_backbone(input_ids=story, profile_code=model.encoder(ids))
    assert model.encoder.output_slots == 4
    assert encoded.shape == (1, 3, 8)
    assert model.expand_frames(encoded[0]).shape == (3 * model.upsample_factor, 8)
    torch.testing.assert_close(encoded, explicit)
