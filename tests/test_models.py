from types import SimpleNamespace

import torch

from src.edit_regen import models
from src.edit_regen.text_config import TextModelArguments, TextTrainingArguments


class FakeTokenizer:
    pad_token_id = None
    eos_token_id = 2
    copy_token_id = 99

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.source = source
        cls.kwargs = kwargs
        return cls()


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.source = source
        cls.kwargs = kwargs
        return cls()


def test_public_auto_model_selection_and_v5_dtype(monkeypatch, tmp_path):
    for name in (
        "default_olmo2",
        "default_llama32",
        "default_gemma",
        "default_falcon",
        "smol",
    ):
        assert models.model_to_llm_for_causal_cls[name] is models.AutoModelForCausalLM
    monkeypatch.setitem(models.model_to_tokenizer, "smol", FakeTokenizer)
    monkeypatch.setitem(models.model_to_llm_for_causal_cls, "smol", FakeModel)
    model_args = TextModelArguments(model_name_or_path="fake", llm_name="smol")
    training_args = TextTrainingArguments(
        output_dir=str(tmp_path), bf16=True, report_to="none"
    )
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert FakeModel.kwargs["dtype"] is torch.bfloat16
    assert FakeModel.kwargs["attn_implementation"] == "sdpa"
    assert model.copy_token_id == 99


def test_checkpoint_requires_matching_keys(tmp_path):
    model = FakeModel()
    good = tmp_path / "good.pt"
    torch.save(model.state_dict(), good)
    models._load_pretrained_weights_if_any(model, str(good))
    bad = tmp_path / "bad.pt"
    torch.save({"unrelated": torch.ones(1)}, bad)
    try:
        models._load_pretrained_weights_if_any(model, str(bad))
    except ValueError as error:
        assert "No checkpoint keys" in str(error)
    else:
        raise AssertionError("mismatched checkpoint was accepted")
