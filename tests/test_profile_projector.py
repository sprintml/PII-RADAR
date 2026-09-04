import pytest
import torch
from torch import nn

from src.edit_regen.config import ProfileProjectorConfig
from src.edit_regen.models.profile_projector import ProfileProjector


def test_profile_projector_shape_topology_dtype_and_gradients():
    torch.manual_seed(29)
    embedding = nn.Embedding(31, 12, dtype=torch.float64)
    original_embedding = embedding.weight.detach().clone()
    model = ProfileProjector(
        input_dim=8,
        embedding_layer=embedding,
        config=ProfileProjectorConfig(intermediate_dim=16),
    )

    assert model.input_dim == 8
    assert model.output_dim == 12
    assert model.input_projection.in_features == 8
    assert model.input_projection.out_features == 16
    assert isinstance(model.activation, nn.SiLU)
    assert model.output_projection.in_features == 16
    assert model.output_projection.out_features == 12
    assert isinstance(model.output_norm, nn.RMSNorm)
    assert model.output_norm.elementwise_affine
    assert model.alpha.shape == torch.Size([])
    assert all(parameter.dtype is torch.float32 for parameter in model.parameters())
    torch.testing.assert_close(embedding.weight, original_embedding)

    pooled = torch.randn(3, 2, 8, dtype=torch.float64, requires_grad=True)
    output = model(pooled)
    assert output.shape == (3, 2, 12)
    assert output.dtype is torch.float32
    assert torch.isfinite(output).all()

    output.square().sum().backward()
    assert pooled.grad is not None
    assert pooled.grad.abs().sum() > 0
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert embedding.weight.grad is None


def test_profile_projector_automatic_and_explicit_alpha_initialization():
    embedding = nn.Embedding.from_pretrained(
        torch.tensor([[3.0, 4.0], [0.0, 0.0]]),
        freeze=False,
    )
    automatic = ProfileProjector(
        3,
        embedding,
        ProfileProjectorConfig(intermediate_dim=5),
    )
    explicit = ProfileProjector(
        3,
        embedding,
        ProfileProjectorConfig(intermediate_dim=5, alpha_init=0.25),
    )

    torch.testing.assert_close(automatic.alpha.detach(), torch.tensor(2.5))
    torch.testing.assert_close(explicit.alpha.detach(), torch.tensor(0.25))


def test_profile_projector_applies_alpha_after_rms_norm():
    embedding = nn.Embedding(7, 4)
    model = ProfileProjector(
        3,
        embedding,
        ProfileProjectorConfig(intermediate_dim=5, alpha_init=2.5),
    )
    inputs = torch.randn(2, 1, 3)

    hidden = model.input_projection(inputs)
    hidden = model.activation(hidden)
    hidden = model.output_projection(hidden)
    expected = 2.5 * model.output_norm(hidden)
    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize(
    ("input_dim", "embedding", "config", "error_type", "error"),
    [
        (True, nn.Embedding(7, 4), ProfileProjectorConfig(), TypeError, "integer"),
        (0, nn.Embedding(7, 4), ProfileProjectorConfig(), ValueError, "positive"),
        (3, nn.Linear(3, 4), ProfileProjectorConfig(), TypeError, "Embedding"),
        (3, nn.Embedding(7, 4), object(), TypeError, "ProfileProjectorConfig"),
        (
            3,
            nn.Embedding(7, 4),
            ProfileProjectorConfig(intermediate_dim=0),
            ValueError,
            "positive integer",
        ),
        (
            3,
            nn.Embedding(7, 4),
            ProfileProjectorConfig(rms_norm_eps=0),
            ValueError,
            "finite and positive",
        ),
        (
            3,
            nn.Embedding(7, 4),
            ProfileProjectorConfig(alpha_init=0),
            ValueError,
            "positive finite",
        ),
    ],
)
def test_profile_projector_rejects_invalid_constructor_arguments(
    input_dim,
    embedding,
    config,
    error_type,
    error,
):
    with pytest.raises(error_type, match=error):
        ProfileProjector(input_dim, embedding, config)


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        (torch.randn(3), "shaped"),
        (torch.randn(2, 1, 4), "match input_dim"),
    ],
)
def test_profile_projector_rejects_invalid_inputs(inputs, error):
    model = ProfileProjector(
        3,
        nn.Embedding(7, 4),
        ProfileProjectorConfig(intermediate_dim=5),
    )
    with pytest.raises(ValueError, match=error):
        model(inputs)
