import pytest
import torch
from transformers import ModernBertConfig, ModernBertModel

from src.edit_regen.config import ProfileEncoderConfig
from src.edit_regen.models import ModernBertProfileEncoder


def _profile_config():
    return ProfileEncoderConfig(
        kind="modernbert",
        hidden_dim=768,
        depth=22,
        num_attention_heads=12,
        feedforward_dim=1152,
        dropout=0.0,
        max_position_embeddings=8192,
        pretrained=False,
        pooling="mean",
    )


def _modernbert():
    config = ModernBertConfig(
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
    return ModernBertModel(config), _profile_config()


def test_modernbert_profile_encoder_uses_official_masked_mean_and_gradients():
    torch.manual_seed(31)
    backbone, config = _modernbert()
    model = ModernBertProfileEncoder(backbone, config).train()
    input_ids = torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

    pooled = model(input_ids, mask)
    hidden = backbone(input_ids=input_ids, attention_mask=mask).last_hidden_state
    expected = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    torch.testing.assert_close(pooled, expected.unsqueeze(1))
    assert pooled.shape == (2, 1, 768)
    pooled.square().mean().backward()
    assert pooled.dtype is torch.float32
    assert all(parameter.dtype is torch.float32 for parameter in model.parameters())
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_modernbert_profile_encoder_rejects_spoofed_width():
    backbone = ModernBertModel(
        ModernBertConfig(
            vocab_size=64,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=3,
            max_position_embeddings=32,
            local_attention=8,
            layer_types=["full_attention", "sliding_attention"],
            classifier_pooling="mean",
            pad_token_id=0,
            cls_token_id=1,
            sep_token_id=2,
        )
    )
    profile_config = _profile_config()
    backbone.config.hidden_size = profile_config.hidden_dim

    with pytest.raises(ValueError, match="input/output widths"):
        ModernBertProfileEncoder(backbone, profile_config)


def test_modernbert_pooling_ignores_right_padding():
    torch.manual_seed(37)
    backbone, config = _modernbert()
    model = ModernBertProfileEncoder(backbone, config).eval()
    with torch.no_grad():
        short = model(torch.tensor([[1, 7, 2]]), torch.ones(1, 3, dtype=torch.long))
        padded = model(
            torch.tensor([[1, 7, 2, 0, 0]]),
            torch.tensor([[1, 1, 1, 0, 0]]),
        )
    torch.testing.assert_close(short, padded, rtol=1e-5, atol=1e-6)


def test_modernbert_contextualization_is_bidirectional():
    torch.manual_seed(41)
    backbone, config = _modernbert()
    model = ModernBertProfileEncoder(backbone, config).eval()
    original = torch.tensor([[1, 7, 8, 2]])
    changed_future = torch.tensor([[1, 7, 9, 2]])
    mask = torch.ones_like(original)

    with torch.no_grad():
        original_states = model.model(
            input_ids=original,
            attention_mask=mask,
        ).last_hidden_state
        changed_states = model.model(
            input_ids=changed_future,
            attention_mask=mask,
        ).last_hidden_state

    assert all(
        layer.attn.is_causal is False for layer in model.model.layers
    )
    assert not torch.allclose(original_states[:, 1], changed_states[:, 1])
