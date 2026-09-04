import torch
from transformers import ModernBertConfig, ModernBertModel

from src.edit_regen.config import ProfileEncoderConfig, ProfileQFormerConfig
from src.edit_regen.models import ModernBERTwQFormer, ProfileQFormer


def test_profile_qformer_is_single_head_masked_and_differentiable():
    torch.manual_seed(47)
    config = ProfileQFormerConfig(
        num_query_tokens=4,
        num_attention_heads=1,
        intermediate_dim=12,
    )
    module = ProfileQFormer(12, config).train()
    memory = torch.randn(2, 5, 12, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    changed_padding = memory.detach().clone()
    changed_padding[0, 3:].add_(100.0)

    output = module(memory, mask)
    changed = module(changed_padding, mask)

    assert output.shape == (2, 4, 12)
    assert module.self_attention.num_heads == 1
    assert module.cross_attention.num_heads == 1
    torch.testing.assert_close(output[0], changed[0])
    output.square().mean().backward()
    assert memory.grad is not None
    assert module.query_tokens.grad is not None
    assert all(parameter.dtype is torch.float32 for parameter in module.parameters())


def test_modernbert_with_qformer_returns_configured_slots_and_gradients():
    torch.manual_seed(53)
    backbone = ModernBertModel(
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
    encoder_config = ProfileEncoderConfig(
        kind="modernbert_qformer",
        hidden_dim=768,
        depth=22,
        num_attention_heads=12,
        feedforward_dim=1152,
        dropout=0.0,
        max_position_embeddings=8192,
        pretrained=False,
        pooling="qformer",
    )
    model = ModernBERTwQFormer(
        backbone,
        encoder_config,
        ProfileQFormerConfig(num_query_tokens=4, intermediate_dim=768),
    ).train()
    ids = torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

    output = model(ids, mask)

    assert output.shape == (2, 4, 768)
    assert model.output_slots == 4
    output.square().mean().backward()
    assert model.qformer.query_tokens.grad is not None
    assert any(parameter.grad is not None for parameter in model.model.parameters())
