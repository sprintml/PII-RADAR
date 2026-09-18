from types import SimpleNamespace

import pytest
import torch

from src.edit_regen import finetune
from src.edit_regen.runtime import save_training_checkpoint


def test_training_checkpoint_saves_only_canonical_model_file(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    model = Model()
    trainer = SimpleNamespace(
        model=model,
        accelerator=SimpleNamespace(unwrap_model=lambda wrapped: wrapped),
    )
    training_args = SimpleNamespace(output_dir=str(tmp_path), should_save=True)

    checkpoint = save_training_checkpoint(trainer, training_args)

    assert checkpoint == tmp_path / "model.pth"
    assert {path.name for path in tmp_path.iterdir()} == {"model.pth"}
    assert set(torch.load(checkpoint, weights_only=True)) == {"weight"}


def test_training_entrypoint_always_ends_accelerator(monkeypatch):
    training_args = SimpleNamespace(
        seed=123,
        gradient_checkpointing=False,
        process_index=1,
    )
    data_args = SimpleNamespace()
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    accelerator = SimpleNamespace(end_training=lambda: ended.append(True))
    trainer = SimpleNamespace(accelerator=accelerator)
    ended = []

    monkeypatch.setattr(
        finetune,
        "parse_args",
        lambda config: (SimpleNamespace(), data_args, training_args),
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
    monkeypatch.setattr(
        finetune,
        "get_trainer",
        lambda loaded_model, tokenizer, data, args: trainer,
    )
    monkeypatch.setattr(
        finetune,
        "run_training",
        lambda current_trainer, args: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        finetune.train(SimpleNamespace())

    assert ended == [True]
