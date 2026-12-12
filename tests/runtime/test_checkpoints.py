"""`save_training_checkpoint`: what a finished run leaves in its output directory."""

from types import SimpleNamespace

import torch

from src.edit_regen.runtime import save_training_checkpoint


class OneWeight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


def test_training_checkpoint_saves_only_canonical_model_file(tmp_path):
    trainer = SimpleNamespace(
        model=OneWeight(),
        accelerator=SimpleNamespace(unwrap_model=lambda wrapped: wrapped),
    )
    training_args = SimpleNamespace(output_dir=str(tmp_path), should_save=True)

    checkpoint = save_training_checkpoint(trainer, training_args)

    assert checkpoint == tmp_path / "model.pth"
    assert {path.name for path in tmp_path.iterdir()} == {"model.pth"}
    assert set(torch.load(checkpoint, weights_only=True)) == {"weight"}
