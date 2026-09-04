import copy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.models import (
    assert_fresh_lora,
    inject_qwen_attention_lora,
    lora_named_parameters,
)


def _qwen(dtype=torch.bfloat16):
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=16,
            use_cache=False,
        )
    ).to(dtype=dtype)
    model.requires_grad_(False)
    return model.eval()


def test_fresh_qwen_lora_has_exact_parity_and_fp32_topology():
    torch.manual_seed(41)
    base = _qwen()
    treatment = copy.deepcopy(base)
    inventory = inject_qwen_attention_lora(
        treatment,
        rank=8,
        alpha=8,
        dropout=0,
        expected_layers=2,
    )
    assert_fresh_lora(inventory, treatment)
    named = lora_named_parameters(treatment)

    assert len(inventory.module_names) == 8
    assert len(named) == 16
    assert all(parameter.dtype is torch.float32 for _, parameter in named)
    assert all(
        torch.count_nonzero(parameter) == 0
        for name, parameter in named
        if name.endswith(".lora_B")
    )
    assert {
        parameter.dtype
        for name, parameter in treatment.named_parameters()
        if not name.endswith((".lora_A", ".lora_B"))
        and parameter.is_floating_point()
    } == {torch.bfloat16}

    input_ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        reference = base(input_ids=input_ids, attention_mask=mask).logits
        actual = treatment(input_ids=input_ids, attention_mask=mask).logits
    assert torch.equal(reference, actual)


def test_lora_gradients_and_base_parameters_keep_precision_boundaries():
    treatment = _qwen()
    inject_qwen_attention_lora(
        treatment,
        rank=8,
        alpha=8,
        dropout=0,
        expected_layers=2,
    )
    output = treatment(
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
    ).logits.float().sum()
    output.backward()

    assert all(
        parameter.grad is not None and parameter.grad.dtype is torch.float32
        for _, parameter in lora_named_parameters(treatment)
    )
    assert all(
        parameter.grad is None
        for name, parameter in treatment.named_parameters()
        if not name.endswith((".lora_A", ".lora_B"))
    )
