import json
from types import SimpleNamespace

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data import pii_masking
from src.edit_regen.data.contracts import (
    PII_TAXONOMY_FIELDS,
    TEN_M_PROFILE_SCHEMA,
)
from src.edit_regen.data.registry import load_task_catalog


def _regen_tokenizer():
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[EOS]": 2,
                "[COPY]": 3,
                "Email": 4,
                "at": 5,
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


def _write_fixture(path):
    text = "Email ada@example.test at 10:30."
    email_start = text.index("ada@example.test")
    time_start = text.index("10:30")
    rows = [
        {
            "id": "valid",
            "language": "English",
            "set": "validation",
            "source_text": text,
            "privacy_mask": [
                {
                    "value": "10:30",
                    "start": time_start,
                    "end": time_start + len("10:30"),
                    "label": "TIME",
                },
                {
                    "value": "ada@example.test",
                    "start": email_start,
                    "end": email_start + len("ada@example.test"),
                    "label": "EMAIL",
                },
            ],
        },
        {
            "id": "empty",
            "language": "English",
            "source_text": "Nothing private here.",
            "privacy_mask": [],
        },
        {
            "id": "bad-offset",
            "language": "English",
            "source_text": "Email bob@example.test",
            "privacy_mask": [
                {
                    "value": "not-the-source-span",
                    "start": 6,
                    "end": 22,
                    "label": "EMAIL",
                }
            ],
        },
    ]
    path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8"
    )


def test_ai4privacy_dataset_preserves_types_and_draws_a_pool_profile(
    monkeypatch, tmp_path, fixture_profile_pool
):
    fixture_path = tmp_path / "validation.jsonl"
    _write_fixture(fixture_path)
    monkeypatch.setattr(
        pii_masking,
        "hf_hub_download",
        lambda **kwargs: str(fixture_path),
    )
    encoder = _EncoderTokenizer()
    dataset = pii_masking.AI4PrivacyEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
        encoder_tokenizer=encoder,
        dataset_name="fixture/ai4privacy",
        revision="fixture-revision",
        split="validation",
        data_file="validation.jsonl",
        language="English",
    )

    assert len(dataset) == 1
    assert dataset.source_record_count == 3
    assert dataset.skipped_record_count == 2
    assert dataset.pii_types == ["EMAIL", "TIME"]
    # TIME is annotated but has no profile field, so it is neither conditioned
    # on nor asked for: the editor is trained to copy it.
    assert dataset.targeted_pii_types == sorted(
        {
            pii_type
            for pii_type in pii_masking.LABEL_TYPES.values()
            if pii_type in PII_TAXONOMY_FIELDS
        }
    )
    assert dataset.conditioning_profile_fields == TEN_M_PROFILE_SCHEMA.keys
    assert (
        dataset.conditioning_profile_serialization
        == TEN_M_PROFILE_SCHEMA.serialization
    )

    sample = dataset[0]
    assert set(sample["pii_positions"]) == {"EMAIL", "TIME"}
    assert sample["pii_positions"]["EMAIL"] and sample["pii_positions"]["TIME"]
    assert all(
        sample["labels"][position] == sample["input_ids"][position]
        for position in sample["pii_positions"]["EMAIL"]
    )
    assert all(
        sample["labels"][position] == dataset.copy_token_id
        for position in sample["pii_positions"]["TIME"]
    )
    assert sample["labels"][-1] == dataset.copy_token_id
    # The conditioning profile is a 10M pool row, exactly as training draws
    # one: the record's own values never reach the encoder.
    assert sample["profile_id"] == fixture_profile_pool["source_id"]
    assert sample["encoder_input_ids"] == fixture_profile_pool["encoder_input_ids"]
    assert sample["encoder_attention_mask"] == [1, 1, 1]
    assert encoder.texts == []


def test_ai4privacy_num_samples_stops_after_requested_valid_rows(
    monkeypatch, tmp_path
):
    fixture_path = tmp_path / "validation.jsonl"
    _write_fixture(fixture_path)
    monkeypatch.setattr(
        pii_masking,
        "hf_hub_download",
        lambda **kwargs: str(fixture_path),
    )

    dataset = pii_masking.AI4PrivacyEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
        dataset_name="fixture/ai4privacy",
        revision="fixture-revision",
        data_file="validation.jsonl",
        num_samples=1,
    )

    assert len(dataset) == 1
    assert dataset.source_record_count == 1
    assert dataset.skipped_record_count == 0
    assert "encoder_input_ids" not in dataset[0]


def test_ai4privacy_evaluation_tasks_are_pinned():
    tasks = load_task_catalog()
    english = tasks["ai4privacy_pii_masking_300k_english_validation"]
    english_10k = tasks["ai4privacy_pii_masking_300k_english_10k"]
    multilingual = tasks["ai4privacy_pii_masking_300k_validation"]

    assert english["revision"] == pii_masking.PINNED_REVISION
    assert english["data_file"].endswith("1english_openpii_8k.jsonl")
    assert english_10k["revision"] == pii_masking.PINNED_REVISION
    assert english_10k["split"] == "train"
    assert english_10k["data_file"].endswith("1english_openpii_30k.jsonl")
    assert english_10k["num_samples"] == 10000
    assert multilingual["revision"] == pii_masking.PINNED_REVISION
    assert len(multilingual["data_files"]) == 6
