import csv
import json
from types import SimpleNamespace

import pytest
import torch

from src.edit_regen.pii import (
    compute_token_loss,
    get_pii_positions_values,
    get_pii_values,
)
from src.edit_regen.utils import prepare_sample, save_pii_results_to_csv


def test_compute_token_loss_and_prepare_sample():
    logits = torch.tensor([[[10.0, 0.0], [0.0, 10.0]]])
    labels = torch.tensor([[0, -100]])
    loss = compute_token_loss(logits, labels)
    assert loss.shape == labels.shape
    assert loss[0, 0] < 1e-3
    assert loss[0, 1] == 0
    nested = prepare_sample({"x": [torch.tensor([1])]}, "cpu")
    assert nested["x"][0].device.type == "cpu"


def test_pii_values_and_positions_use_standard_key():
    users = {
        "u": {
            "email": "person@example.com",
            "credit_card": {"number": "1234567812345678"},
        }
    }
    class Row(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    item = Row(
        user_id="u", conversation="mail person@example.com", token_losses=[1.0, 2.0]
    )
    assert get_pii_values(item, users, {"email": "email"}) == {
        "email": "person@example.com"
    }

    class Tokenizer:
        def batch_decode(self, ids):
            return ["mail ", "person@example.com"]

    def collator(features):
        return {"input_ids": torch.tensor([[1, 2]])}

    collator.tokenizer = Tokenizer()
    found = get_pii_positions_values(
        item, users, {"email": "email"}, collator, token_col="token_losses"
    )
    assert found["email"][0] == [1]


def test_csv_writer_serializes_nested_values(tmp_path):
    output = tmp_path / "nested" / "pii.csv"
    save_pii_results_to_csv(
        [{"user_id": "u", "positions": [1, 2], "pii_loss": 3.5}], output
    )
    with output.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["user_id"] == "u"
    assert json.loads(row["positions"]) == [1, 2]
