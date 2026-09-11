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
    monkeypatch, tmp_path, fixture_profile_pool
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

    # `institution` is outside PROFILE_KEYS, so the second record annotates
    # nothing the editor rewrites -- a document to copy unchanged, which is an
    # evaluation record rather than a record to drop.
    assert len(dataset) == 2
    assert dataset.skipped_record_count == 0
    assert dataset.record_kind_counts == {
        "targeted": 1, "untargeted_only": 0, "no_pii": 1
    }
    copy_only = dataset[1]
    assert copy_only["pii_positions"] == {}
    assert all(
        label == dataset.copy_token_id for label in copy_only["labels"]
    )

    sample = dataset[0]
    # Spans and the profile both speak the shared taxonomy: the annotated
    # attribute `email` is reported as EMAIL and conditioned on as the 10M
    # field of the same name, in the grammar training renders.
    assert set(sample["pii_positions"]) == {"EMAIL"}
    assert sample["pii_positions"]["EMAIL"]
    # The record's annotation defines the spans; the profile it is rewritten
    # towards is drawn from the 10M pool, as in training.
    assert sample["profile_id"] == fixture_profile_pool["source_id"]
    assert sample["encoder_input_ids"] == fixture_profile_pool["encoder_input_ids"]
    assert sample["encoder_attention_mask"] == [1, 1, 1]
    assert encoder.texts == []
