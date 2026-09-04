import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.profiles import evaluation as privasis_evaluation


def _regen_tokenizer():
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[EOS]": 2,
                "[COPY]": 3,
                "Contact": 4,
                "ada@example.test": 5,
                "at": 6,
                "Acme": 7,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.copy_token_id = tokenizer.convert_tokens_to_ids("[COPY]")
    tokenizer.padding_side = "left"
    return tokenizer


class _EncoderTokenizer:
    def __init__(self):
        self.texts = []

    def __call__(self, text, **kwargs):
        assert kwargs == {
            "add_special_tokens": True,
            "padding": False,
            "truncation": False,
        }
        self.texts.append(text)
        return {"input_ids": [101, 17, 102]}


def test_conditioned_privasis_uses_only_contract_profile_keys(
    monkeypatch, tmp_path
):
    parquet_path = tmp_path / "fixture.parquet"
    rows = [
        {
            "id": "allowed",
            "original_record": "Contact ada@example.test at Acme",
            "annotated_attributes": json.dumps(
                {
                    "profile": {
                        "email": "ada@example.test",
                        "institution": "Acme",
                    }
                }
            ),
        },
        {
            "id": "arbitrary-only",
            "original_record": "Contact Acme",
            "annotated_attributes": json.dumps(
                {"profile": {"institution": "Acme"}}
            ),
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    monkeypatch.setattr(
        privasis_evaluation,
        "hf_hub_download",
        lambda **kwargs: str(parquet_path),
    )
    encoder = _EncoderTokenizer()

    dataset = privasis_evaluation.PrivasisEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
        encoder_tokenizer=encoder,
        dataset_name="fixture/privasis",
        subset="vanilla",
        split="validation",
    )

    assert len(dataset) == 1
    assert dataset.skipped_record_count == 1
    sample = dataset[0]
    assert set(sample["pii_positions"]) == {"email"}
    assert sample["pii_positions"]["email"]
    assert sample["encoder_input_ids"] == [101, 17, 102]
    assert sample["encoder_attention_mask"] == [1, 1, 1]
    assert encoder.texts == ["email: ada@example.test"]
