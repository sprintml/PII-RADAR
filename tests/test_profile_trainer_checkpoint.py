from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import TrainingArguments

from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer


class _AdapterModel(nn.Module):
    def __init__(self, adapter_value: float, *, dtype=torch.float32):
        super().__init__()
        self.adapter = nn.Parameter(torch.tensor(adapter_value, dtype=dtype))
        self.frozen_decoder = nn.Parameter(
            torch.tensor(41.0),
            requires_grad=False,
        )
        self.config = type("Config", (), {"use_cache": False})()

    def forward(
        self,
        input_ids,
        labels=None,
        num_items_in_batch=None,
        **kwargs,
    ):
        del labels, num_items_in_batch, kwargs
        batch_size, sequence_length = input_ids.shape
        logits = self.adapter.expand(batch_size, sequence_length + 1, 8)
        return {
            "loss": (self.adapter - 2.0).square(),
            "logits": logits,
        }

    def checkpoint_metadata(self):
        return {"checkpoint_type": "test_profile_adapter", "format_version": 1}

    def checkpoint_state_dict(self):
        return {"adapter": self.adapter}


class _ProfileDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        del index
        return {
            "input_ids": torch.tensor([1, 2]),
            "labels": torch.tensor([1, 2]),
            "attention_mask": torch.ones(2, dtype=torch.long),
        }


def _collate(rows):
    return {
        name: torch.stack([row[name] for row in rows])
        for name in rows[0]
    }


def _trainer(model, output_dir: Path, *, max_steps: int):
    return ProfileEncodingTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir),
            max_steps=max_steps,
            per_device_train_batch_size=2,
            learning_rate=0.1,
            save_strategy="steps",
            save_steps=1,
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=_ProfileDataset(),
        data_collator=_collate,
    )


def test_profile_trainer_checkpoints_only_adapter_and_resumes(tmp_path):
    model = _AdapterModel(0.0)
    trainer = _trainer(model, tmp_path, max_steps=1)
    trainer.train()

    first_checkpoint = tmp_path / "checkpoint-1"
    payload = torch.load(first_checkpoint / "model.pth", weights_only=True)
    assert set(payload["state_dict"]) == {"adapter"}
    assert payload["metadata"]["checkpoint_type"] == "test_profile_adapter"
    assert not (first_checkpoint / "model.safetensors").exists()
    assert not (first_checkpoint / "pytorch_model.bin").exists()
    assert (first_checkpoint / "optimizer.pt").is_file()
    assert (first_checkpoint / "trainer_state.json").is_file()
    optimizer_payload = torch.load(
        first_checkpoint / "optimizer.pt",
        weights_only=True,
    )
    assert all(
        not value.is_floating_point() or value.dtype is torch.float32
        for state in optimizer_payload["state"].values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )

    saved_adapter = model.adapter.detach().clone()
    restored = _AdapterModel(-9.0)
    resumed_trainer = _trainer(restored, tmp_path, max_steps=2)
    resumed_trainer._load_from_checkpoint(first_checkpoint)
    torch.testing.assert_close(restored.adapter, saved_adapter)
    assert restored.frozen_decoder.item() == 41.0

    resumed_trainer.train(resume_from_checkpoint=str(first_checkpoint))
    assert resumed_trainer.state.global_step == 2
    second_payload = torch.load(
        tmp_path / "checkpoint-2" / "model.pth",
        weights_only=True,
    )
    assert set(second_payload["state_dict"]) == {"adapter"}

    with torch.no_grad():
        restored.adapter.fill_(-7.0)
    resumed_trainer.state.best_model_checkpoint = str(first_checkpoint)
    resumed_trainer._load_best_model()
    torch.testing.assert_close(restored.adapter, saved_adapter)


def test_profile_trainer_rejects_non_fp32_optimizer_parameters(tmp_path):
    with pytest.raises(ValueError, match="FP32 trainable parameters"):
        _trainer(
            _AdapterModel(0.0, dtype=torch.bfloat16),
            tmp_path,
            max_steps=1,
        )
