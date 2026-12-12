"""Full-weight checkpoint writing for the leakage models.

Every checkpoint is ``<dir>/non_lora_trainables.bin``: ``torch.save`` of the
full ``model.state_dict()`` (``model.layers.*``, ``lm_head.weight``, ...), in
bf16 when training in bf16 - the layout the source's DeepSpeed runs wrote and
the attacks load with ``models.load_pretrained_weights``.
"""

from __future__ import annotations

import os

import torch
from transformers import TrainerCallback

from .models import CHECKPOINT_FILENAME


def state_dict_for_saving(state_dict, bf16: bool):
    """Cast floating tensors to bf16 when training in bf16, on CPU.

    Under DeepSpeed bf16 the weights already are bf16 (a no-op); without it
    the fp32 master weights are stored in the same bf16 layout.
    """
    out = {}
    for name, tensor in state_dict.items():
        tensor = tensor.detach()
        if bf16 and tensor.is_floating_point():
            tensor = tensor.to(torch.bfloat16)
        out[name] = tensor.cpu()
    return out


class FullModelEpochCheckpointCallback(TrainerCallback):
    """Save the full ``model.state_dict()`` at chosen epochs.

    Writes ``<output_dir>/epoch_<k>/non_lora_trainables.bin`` every
    ``every_epochs`` epochs and at each epoch in ``at_epochs``. Unlike HF
    ``save_strategy`` this stores only weights (no optimizer state). The
    greedy-extraction runs use it for their intermediate epochs (Tab. 16).
    Supports DDP and ZeRO-2 (full weights on every rank), not ZeRO-3.
    """

    FILENAME = CHECKPOINT_FILENAME

    def __init__(self, every_epochs: int = 0, at_epochs=()):
        self.every_epochs = int(every_epochs or 0)
        self.at_epochs = frozenset(int(epoch) for epoch in at_epochs)

    def _wanted(self, epoch: int) -> bool:
        if epoch <= 0:
            return False
        if self.every_epochs > 0 and epoch % self.every_epochs == 0:
            return True
        return epoch in self.at_epochs

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        del kwargs
        if model is None:
            return control
        # state.epoch is fractional at epoch end (e.g. 4.997), so round.
        epoch = int(round(float(state.epoch or 0.0)))
        if not self._wanted(epoch) or not state.is_world_process_zero:
            return control
        out_dir = os.path.join(args.output_dir, f"epoch_{epoch}")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, self.FILENAME)
        torch.save(state_dict_for_saving(model.state_dict(), args.bf16), output_path)
        print(f"  Saved full model weights (epoch {epoch}) to {output_path}")
        return control


__all__ = ["FullModelEpochCheckpointCallback", "state_dict_for_saving"]
