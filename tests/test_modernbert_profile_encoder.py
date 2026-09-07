from types import SimpleNamespace

import pytest
import torch
from transformers import ModernBertConfig, ModernBertModel

from src.edit_regen.config import ProfileEncoderConfig
from src.edit_regen.models import ModernBertProfileEncoder


def _profile_config(pooling="mean"):
    return ProfileEncoderConfig(
        kind="modernbert",
        hidden_dim=768,
        depth=22,
        num_attention_heads=12,
        feedforward_dim=1152,
        dropout=0.0,
        max_position_embeddings=8192,
        pretrained=False,
        pooling=pooling,
    )


def _modernbert(pooling="mean"):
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
    return ModernBertModel(config), _profile_config(pooling)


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


@pytest.mark.parametrize("pooling", ["mean", "windowed_mean"])
def test_modernbert_pooling_ignores_right_padding(pooling):
    torch.manual_seed(37)
    backbone, config = _modernbert(pooling)
    model = ModernBertProfileEncoder(backbone, config).eval()
    with torch.no_grad():
        short = model(torch.tensor([[1, 7, 2]]), torch.ones(1, 3, dtype=torch.long))
        padded = model(
            torch.tensor([[1, 7, 2, 0, 0]]),
            torch.tensor([[1, 1, 1, 0, 0]]),
        )
    torch.testing.assert_close(short, padded, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "groups",
    [
        ("A", "A", "A", "A"),
        ("AB", "A", "B", "A"),
        ("ABC", "AB", "BC", "AB"),
        ("ABCDE", "ABC", "CDE", "BCD"),
        ("ABCDEF", "ABC", "DEF", "BCD"),
        ("ABCDEFG", "ABCD", "DEFG", "BCDE"),
        ("ABCDEFGH", "ABCD", "EFGH", "CDEF"),
    ],
)
def test_windowed_mean_exact_windows_and_gradients(monkeypatch, groups):
    torch.manual_seed(43)
    backbone, config = _modernbert("windowed_mean")
    model = ModernBertProfileEncoder(backbone, config)
    hidden = torch.randn(1, len(groups[0]), 768, requires_grad=True)
    monkeypatch.setattr(
        backbone, "forward", lambda **kwargs: SimpleNamespace(last_hidden_state=hidden)
    )
    # Omitting the mask makes every token valid.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = model(torch.ones(1, len(groups[0]), dtype=torch.long))
    expected = torch.stack(
        [
            hidden[:, [ord(token) - ord("A") for token in group]].mean(1)
            for group in groups
        ],
        dim=1,
    )

    assert model.output_slots == 4
    assert output.shape == (1, 4, 768)
    assert output.dtype is torch.float32
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(
        torch.autograd.grad(output.square().sum(), hidden)[0],
        torch.autograd.grad(expected.square().sum(), hidden)[0],
    )


def test_windowed_mean_uses_valid_token_ranks_in_mixed_length_batch(monkeypatch):
    backbone, config = _modernbert("windowed_mean")
    model = ModernBertProfileEncoder(backbone, config)
    # The same five tokens with right padding, left padding, and masked gaps,
    # followed by an eight-token example and a single-token example.
    values = torch.tensor(
        [
            [1, 4, 9, 16, 25, 999, 999, 999],
            [999, 999, 999, 1, 4, 9, 16, 25],
            [1, 999, 4, 9, 999, 16, 999, 25],
            [1, 4, 9, 16, 25, 36, 49, 64],
            [999, 999, 999, 999, 7, 999, 999, 999],
        ],
        dtype=torch.float32,
    )
    hidden = values.unsqueeze(-1).expand(-1, -1, 768).clone().requires_grad_()
    mask = values != 999
    monkeypatch.setattr(
        backbone, "forward", lambda **kwargs: SimpleNamespace(last_hidden_state=hidden)
    )

    output = model(torch.ones_like(mask, dtype=torch.long), mask)
    expected = torch.tensor(
        [[11, 14 / 3, 50 / 3, 29 / 3]] * 3
        + [[25.5, 7.5, 43.5, 21.5], [7, 7, 7, 7]]
    )
    torch.testing.assert_close(output, expected.unsqueeze(-1).expand(-1, -1, 768))
    output.sum().backward()
    assert torch.count_nonzero(hidden.grad[~mask]) == 0
    assert torch.all(hidden.grad[mask] > 0)


def test_windowed_mean_backpropagates_through_modernbert():
    backbone, config = _modernbert("windowed_mean")
    model = ModernBertProfileEncoder(backbone, config).train()
    ids = torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]])
    mask = ids != 0

    output = model(ids, mask)
    hidden = backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    global_mean = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    torch.testing.assert_close(output[:, 0], global_mean)
    output.square().mean().backward()
    grad = backbone.get_input_embeddings().weight.grad
    assert grad is not None and torch.count_nonzero(grad) > 0
    assert all(parameter.dtype is torch.float32 for parameter in model.parameters())


@pytest.mark.parametrize(
    "mask, error",
    [
        (torch.ones(1, 2), "must match"),
        (torch.tensor([[1, 2, 0]]), "zero or one"),
        (torch.zeros(1, 3), "valid token"),
    ],
)
def test_windowed_mean_rejects_invalid_masks(mask, error):
    backbone, config = _modernbert("windowed_mean")
    model = ModernBertProfileEncoder(backbone, config)
    with pytest.raises(ValueError, match=error):
        model(torch.tensor([[1, 4, 2]]), mask)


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
