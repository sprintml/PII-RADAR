"""Native Qwen attention LoRA: injection parity, precision boundaries and merging."""

import copy

import torch

from src.edit_regen.models import (
    assert_fresh_lora,
    inject_qwen_attention_lora,
    lora_named_parameters,
)
from src.edit_regen.models.lora import merge_qwen_attention_lora
from src.edit_regen.models.regen import NonConditionedQwen3RegenLM
from tests.support.qwen import frozen_qwen, small_qwen_config, tiny_qwen_config


def is_lora(name):
    return name.endswith((".lora_A", ".lora_B"))


def bf16_qwen():
    return frozen_qwen(small_qwen_config(tie_word_embeddings=True), dtype=torch.bfloat16)


def test_fresh_qwen_lora_has_exact_parity_and_fp32_topology():
    torch.manual_seed(41)
    base = bf16_qwen()
    treatment = copy.deepcopy(base)
    inventory = inject_qwen_attention_lora(
        treatment, rank=8, alpha=8, dropout=0, expected_layers=2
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
        if not is_lora(name) and parameter.is_floating_point()
    } == {torch.bfloat16}

    input_ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        reference = base(input_ids=input_ids, attention_mask=mask).logits
        actual = treatment(input_ids=input_ids, attention_mask=mask).logits
    assert torch.equal(reference, actual)


def test_lora_gradients_and_base_parameters_keep_precision_boundaries():
    treatment = bf16_qwen()
    inject_qwen_attention_lora(treatment, rank=8, alpha=8, dropout=0, expected_layers=2)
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
        if not is_lora(name)
    )


def test_merging_native_lora_preserves_qwen_outputs():
    torch.manual_seed(3)
    model = NonConditionedQwen3RegenLM(tiny_qwen_config()).eval()
    model.trainable_components = ("copy_gate",)
    model.slot_token_id = 0
    inject_qwen_attention_lora(model, rank=2, alpha=2, expected_layers=1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_B"):
                parameter.normal_(std=0.01)
    inputs = torch.tensor([[2, 3, 4]])
    before = model.forward_backbone(input_ids=inputs)
    merge_qwen_attention_lora(model)
    after = model.forward_backbone(input_ids=inputs)
    torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-5)
    assert not any(is_lora(name) for name, _ in model.named_parameters())
