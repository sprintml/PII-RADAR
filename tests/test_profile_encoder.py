import pytest
import torch
from torch import nn

from src.edit_regen import models
from src.edit_regen.config import ProfileEncoderConfig


def encoder_config(**overrides) -> ProfileEncoderConfig:
    values = {
        "hidden_dim": 8,
        "depth": 2,
        "num_attention_heads": 2,
        "feedforward_dim": 16,
        "dropout": 0.0,
        "max_position_embeddings": 8,
    }
    values.update(overrides)
    return ProfileEncoderConfig(**values)


def test_profile_encoder_shape_initialization_and_frozen_embedding():
    torch.manual_seed(11)
    embedding = nn.Embedding(31, 12)
    original_embedding = embedding.weight.detach().clone()
    model = models.ProfileEncoder(embedding, encoder_config())

    assert model.embedding_layer is embedding
    assert model.down_projection.in_features == 12
    assert model.down_projection.out_features == 8
    assert not hasattr(model, "up_projection")
    assert len(model.layers) == 2
    assert not torch.equal(
        model.layers[0].linear1.weight,
        model.layers[1].linear1.weight,
    )
    torch.testing.assert_close(embedding.weight, original_embedding)
    assert not embedding.weight.requires_grad

    output = model(
        torch.tensor([[0, 1, 2], [3, 4, 5]]),
        torch.ones(2, 3, dtype=torch.long),
    )
    assert output.shape == (2, 1, 8)
    assert torch.isfinite(output).all()
    output.square().sum().backward()
    assert embedding.weight.grad is None
    scratch_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("embedding_layer.")
    ]
    assert scratch_parameters
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in scratch_parameters
    )


def test_profile_encoder_pooling_and_positions_ignore_padding():
    torch.manual_seed(17)
    model = models.ProfileEncoder(nn.Embedding(31, 12), encoder_config()).eval()
    captured_states = []
    hook = model.final_norm.register_forward_hook(
        lambda _module, _inputs, output: captured_states.append(output.detach())
    )

    right_ids = torch.tensor([[1, 2, 3, 4, 5]])
    right_mask = torch.tensor([[1, 1, 1, 0, 0]])
    left_ids = torch.tensor([[6, 7, 1, 2, 3]])
    left_mask = torch.tensor([[0, 0, 1, 1, 1]])
    with torch.no_grad():
        right_output = model(right_ids, right_mask)
        right_states = captured_states[-1]
        left_output = model(left_ids, left_mask)
    hook.remove()

    expected_pool = right_states[:, :3].mean(dim=1)
    torch.testing.assert_close(right_output, expected_pool.unsqueeze(1))
    torch.testing.assert_close(right_output, left_output, rtol=1e-5, atol=1e-6)

    with torch.no_grad():
        unmasked = model(torch.tensor([[1, 2, 3]]))
        all_valid = model(
            torch.tensor([[1, 2, 3]]),
            torch.ones(1, 3, dtype=torch.bool),
        )
    torch.testing.assert_close(unmasked, all_valid)


def test_profile_encoder_is_bidirectional_and_order_sensitive():
    torch.manual_seed(23)
    model = models.ProfileEncoder(nn.Embedding(31, 12), encoder_config()).eval()
    first_layer_states = []
    hook = model.layers[0].register_forward_hook(
        lambda _module, _inputs, output: first_layer_states.append(output.detach())
    )

    with torch.no_grad():
        ordered = model(torch.tensor([[1, 2, 3, 4]]))
        model(torch.tensor([[1, 2, 3, 5]]))
        reversed_order = model(torch.tensor([[4, 3, 2, 1]]))
    hook.remove()

    assert not torch.allclose(first_layer_states[0][:, 0], first_layer_states[1][:, 0])
    assert not torch.allclose(ordered, reversed_order)


def test_profile_encoder_keeps_embedding_frozen_and_adapter_fp32():
    embedding = nn.Embedding(31, 12, dtype=torch.bfloat16)
    model = models.ProfileEncoder(
        embedding,
        encoder_config(
            hidden_dim=9,
            num_attention_heads=3,
        ),
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.tensor([[1, 2, 3]]))
    assert output.dtype is torch.float32
    assert all(
        parameter.dtype is torch.float32
        for name, parameter in model.named_parameters()
        if not name.startswith("embedding_layer.")
    )

    output.sum().backward()
    assert embedding.weight.dtype is torch.bfloat16
    assert not embedding.weight.requires_grad
    assert embedding.weight.grad is None


@pytest.mark.parametrize(
    ("input_ids", "attention_mask", "error"),
    [
        (torch.tensor([1, 2, 3]), None, "shaped"),
        (torch.tensor([[1, 2, 3]]), torch.ones(1, 2), "matching shapes"),
        (torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2, 0]]), "zero or one"),
        (torch.ones(1, 9, dtype=torch.long), None, "exceeds"),
        (torch.tensor([[1, 2, 3]]), torch.zeros(1, 3), "at least one"),
    ],
)
def test_profile_encoder_rejects_invalid_inputs(input_ids, attention_mask, error):
    model = models.ProfileEncoder(nn.Embedding(31, 12), encoder_config())
    with pytest.raises(ValueError, match=error):
        model(input_ids, attention_mask)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"depth": 0}, "positive integer"),
        ({"hidden_dim": 10, "num_attention_heads": 3}, "divisible"),
        ({"dropout": 1.0}, r"\[0, 1\)"),
        ({"activation": "silu"}, "gelu"),
        ({"layer_norm_eps": 0.0}, "positive"),
        ({"norm_first": "true"}, "boolean"),
        ({"freeze_embedding": "true"}, "boolean"),
        ({"freeze_embedding": False}, "must be true"),
    ],
)
def test_profile_encoder_rejects_invalid_config(overrides, error):
    config = encoder_config(**overrides)
    with pytest.raises(ValueError, match=error):
        models.ProfileEncoder(nn.Embedding(31, 12), config)
