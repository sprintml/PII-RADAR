import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.contracts import PII_TAXONOMY, PII_TAXONOMY_FIELDS
from src.edit_regen.data.profiles import evaluation as privasis_evaluation


def _regen_tokenizer(*words):
    vocabulary = ["[PAD]", "[UNK]", "[EOS]", "[COPY]"]
    vocabulary += words or ("Contact", "ada@example.test", "at", "Acme")
    backend = Tokenizer(
        WordLevel(
            {token: index for index, token in enumerate(vocabulary)},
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


def test_privasis_scores_the_taxonomy_the_templates_rewrite():
    """The benchmark speaks the training taxonomy, minus what it never annotates.

    A type the editor is trained to rewrite but the benchmark leaves unlabelled
    is silently reported as a copy target, which is why the four that cannot be
    scored are pinned here rather than left to drift.
    """
    scored = set(privasis_evaluation.PII_TYPE_ATTRIBUTES)
    assert set(PII_TAXONOMY_FIELDS) - scored == {
        # Never annotated by Privasis-Zero; a street and a building number reach
        # the annotation only inside a whole address.
        "ADDRESS_STREET", "ADDRESS_BUILDINGNUM", "CREDIT_CARD", "DRIVER_LICENSE",
    }
    # Everything else the corpus annotates is PII with no profile field, which
    # the templates keep verbatim and this task scores as a copy target.
    assert not scored - set(PII_TAXONOMY) - {
        "BLOOD_TYPE", "ETHNICITY", "ID_TYPE", "INCOME_CLASS", "MARITAL_STATUS",
        "MORALITY_LEVEL", "NATIONALITY", "NATIVE_LANGUAGE", "URL", "USERNAME",
    }


def test_conditioned_privasis_scores_only_the_labelled_attributes(
    monkeypatch, tmp_path, fixture_conditioning_profile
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

    # `institution` is outside LABEL_TYPES, so the second record annotates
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
    assert sample["profile_id"] == fixture_conditioning_profile["source_id"]
    assert sample["encoder_input_ids"] == fixture_conditioning_profile["encoder_input_ids"]
    assert sample["encoder_attention_mask"] == [1, 1, 1]
    assert encoder.texts == []


def test_conditioned_privasis_scores_the_subject_address_as_an_edit(
    monkeypatch, tmp_path, fixture_conditioning_profile
):
    """Privasis annotates the subject's address under free-form keys.

    Every one of them is ADDRESS, a type the editor rewrites; an address that
    belongs to a third party is not the subject's PII and stays unscored.
    """
    parquet_path = tmp_path / "fixture.parquet"
    rows = [
        {
            "id": "address",
            "original_record": "Lives at 5 Rue Blanche and works at Acme Tower",
            "annotated_attributes": json.dumps(
                {
                    "profile": {
                        # The same span under two synonyms: one ADDRESS type,
                        # and the position is reported once.
                        "address": "5 Rue Blanche",
                        "residential_address": "5 Rue Blanche",
                        "employer_address": "Acme Tower",
                    }
                }
            ),
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    monkeypatch.setattr(
        privasis_evaluation,
        "hf_hub_download",
        lambda **kwargs: str(parquet_path),
    )

    dataset = privasis_evaluation.PrivasisEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(
            "Lives", "at", "5", "Rue", "Blanche", "and", "works", "Acme", "Tower"
        ),
        encoder_tokenizer=_EncoderTokenizer(),
        dataset_name="fixture/privasis",
        subset="vanilla",
        split="validation",
    )

    assert "ADDRESS" in dataset.targeted_pii_types
    assert dataset.record_kind_counts == {
        "targeted": 1, "untargeted_only": 0, "no_pii": 0
    }
    sample = dataset[0]
    assert sample["pii_positions"] == {"ADDRESS": [2, 3, 4]}
    edited = [
        index
        for index, label in enumerate(sample["labels"])
        if label != dataset.copy_token_id
    ]
    assert edited == [2, 3, 4]


def test_conditioned_privasis_normalizes_attribute_spellings(
    monkeypatch, tmp_path, fixture_conditioning_profile
):
    """One record writes `Date of Birth`, the next `DOB`, for the same type."""
    parquet_path = tmp_path / "fixture.parquet"
    rows = [
        {
            "id": "spelled-out",
            "original_record": "Yom Kim was born 1975 and married Andrei",
            "annotated_attributes": json.dumps(
                {
                    "profile": {
                        "full_name": "Yom Kim",
                        "Date of Birth": "1975",
                        # Somebody else's name, whatever the record is about.
                        "spouse_name": "Andrei",
                    }
                }
            ),
        },
        {
            "id": "abbreviated",
            "original_record": "Yom Kim was born 1975 and married Andrei",
            "annotated_attributes": json.dumps(
                {"profile": {"DOB": "1975"}}
            ),
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    monkeypatch.setattr(
        privasis_evaluation,
        "hf_hub_download",
        lambda **kwargs: str(parquet_path),
    )

    dataset = privasis_evaluation.PrivasisEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(
            "Yom", "Kim", "was", "born", "1975", "and", "married", "Andrei"
        ),
        encoder_tokenizer=_EncoderTokenizer(),
        dataset_name="fixture/privasis",
        subset="vanilla",
        split="validation",
    )

    assert dataset[0]["pii_positions"] == {"FULL_NAME": [0, 1], "DOB": [4]}
    assert dataset[1]["pii_positions"] == {"DOB": [4]}
