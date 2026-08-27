import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.collator import RegenTextDocumentDataCollator
from src.edit_regen.models.regen import _label_masks


def _tokenizer():
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_regen_collator_uses_only_standard_batch_keys():
    collator = RegenTextDocumentDataCollator(tokenizer=_tokenizer(), mlm=False)
    batch = collator(
        [
            {"input_ids": [2, 3], "labels": [9, 3], "user_id": "u"},
            {"input_ids": [2], "labels": [9], "user_id": "v"},
        ]
    )
    assert set(batch) == {"input_ids", "attention_mask", "labels", "other_fields"}
    assert not any(key.startswith("batch_") for key in batch)
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["labels"][1, 1].item() == -100


def test_label_masks_separate_copy_and_edit():
    labels = torch.tensor([[10, 2, -100]])
    copy_mask, edit_mask = _label_masks(labels, None, vocab_size=4, copy_token_id=10)
    assert copy_mask.tolist() == [[True, False, False]]
    assert edit_mask.tolist() == [[False, True, False]]
