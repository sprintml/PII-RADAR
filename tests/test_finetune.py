"""The `finetune.train` entry point."""

from types import SimpleNamespace

import pytest

from src.edit_regen import finetune


def test_training_entrypoint_always_ends_accelerator(monkeypatch):
    ended = []
    training_args = SimpleNamespace(seed=123, gradient_checkpointing=False, process_index=1)
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    trainer = SimpleNamespace(accelerator=SimpleNamespace(end_training=lambda: ended.append(True)))

    def fail(current_trainer, args):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        finetune, "parse_args", lambda config: (SimpleNamespace(), SimpleNamespace(), training_args)
    )
    monkeypatch.setattr(finetune, "set_seed", lambda seed: None)
    monkeypatch.setattr(
        finetune,
        "component_configs_from_config",
        lambda config: {"decoder_lora_config": None, "trainable_components_config": None},
    )
    monkeypatch.setattr(
        finetune.models,
        "load_model_and_tokenizer",
        lambda model_args, args: (model, SimpleNamespace()),
    )
    monkeypatch.setattr(finetune, "get_trainer", lambda loaded_model, tokenizer, data, args: trainer)
    monkeypatch.setattr(finetune, "run_training", fail)

    with pytest.raises(RuntimeError, match="boom"):
        finetune.train(SimpleNamespace())

    assert ended == [True]
