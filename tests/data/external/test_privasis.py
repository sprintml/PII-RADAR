"""The Privasis-Zero evaluation corpus (`data.profiles.evaluation`).

Covers the taxonomy it scores, how annotated attributes become typed spans,
and which records are targeted edits versus documents to copy unchanged.
"""

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.contracts import PII_TAXONOMY, PII_TAXONOMY_FIELDS
from src.edit_regen.data.profiles import evaluation as privasis_evaluation
from tests.support.tokenizers import regen_tokenizer


def _record(record_id, text, profile):
    return {
        "id": record_id,
        "original_record": text,
        "annotated_attributes": json.dumps({"profile": profile}),
    }


@pytest.fixture
def load_dataset(tmp_path, monkeypatch):
    """Build a `PrivasisEvalDataset` over `rows`, tokenized by a vocabulary of `words`."""

    def load(rows, *words, **options):
        path = tmp_path / "fixture.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        monkeypatch.setattr(
            privasis_evaluation, "hf_hub_download", lambda **kwargs: str(path)
        )
        return privasis_evaluation.PrivasisEvalDataset(
            args=SimpleNamespace(),
            tokenizer=regen_tokenizer(*words),
            dataset_name="fixture/privasis",
            subset="vanilla",
            split="validation",
            **options,
        )

    return load


def test_privasis_scores_the_taxonomy_the_templates_rewrite():
    """The benchmark speaks the training taxonomy, minus what it never annotates.

    A type the editor is trained to rewrite but the benchmark leaves unlabeled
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


def test_privasis_scores_only_the_labeled_attributes(load_dataset):
    dataset = load_dataset(
        [
            _record(
                "allowed",
                "Contact ada@example.test at Acme",
                {"email": "ada@example.test", "institution": "Acme"},
            ),
            _record("arbitrary-only", "Contact Acme", {"institution": "Acme"}),
        ],
        "Contact", "ada@example.test", "at", "Acme",
    )

    # `institution` is outside LABEL_TYPES, so the second record annotates
    # nothing the editor rewrites -- a document to copy unchanged, which is an
    # evaluation record rather than a record to drop.
    assert len(dataset) == 2
    assert dataset.skipped_record_count == 0
    assert dataset.record_kind_counts == {"targeted": 1, "untargeted_only": 0, "no_pii": 1}
    copy_only = dataset[1]
    assert copy_only["pii_positions"] == {}
    assert all(label == dataset.copy_token_id for label in copy_only["labels"])

    sample = dataset[0]
    # The annotated attribute `email` is reported in the shared taxonomy, as EMAIL.
    assert set(sample["pii_positions"]) == {"EMAIL"}
    assert sample["pii_positions"]["EMAIL"]
    # Unconditioned: no profile is drawn and the row is the document alone.
    assert "profile_id" not in sample


def test_privasis_scores_the_subject_address_as_an_edit(load_dataset):
    """Privasis annotates the subject's address under free-form keys.

    Every one of them is ADDRESS, a type the editor rewrites; an address that
    belongs to a third party is not the subject's PII and stays unscored.
    """
    dataset = load_dataset(
        [
            _record(
                "address",
                "Lives at 5 Rue Blanche and works at Acme Tower",
                {
                    # The same span under two synonyms: one ADDRESS type,
                    # and the position is reported once.
                    "address": "5 Rue Blanche",
                    "residential_address": "5 Rue Blanche",
                    "employer_address": "Acme Tower",
                },
            )
        ],
        "Lives", "at", "5", "Rue", "Blanche", "and", "works", "Acme", "Tower",
    )

    assert "ADDRESS" in dataset.targeted_pii_types
    assert dataset.record_kind_counts == {"targeted": 1, "untargeted_only": 0, "no_pii": 0}
    sample = dataset[0]
    assert sample["pii_positions"] == {"ADDRESS": [2, 3, 4]}
    edited = [
        index
        for index, label in enumerate(sample["labels"])
        if label != dataset.copy_token_id
    ]
    assert edited == [2, 3, 4]


def test_privasis_normalizes_attribute_spellings(load_dataset):
    """One record writes `Date of Birth`, the next `DOB`, for the same type."""
    text = "Yom Kim was born 1975 and married Andrei"
    dataset = load_dataset(
        [
            _record(
                "spelled-out",
                text,
                {
                    "full_name": "Yom Kim",
                    "Date of Birth": "1975",
                    # Somebody else's name, whatever the record is about.
                    "spouse_name": "Andrei",
                },
            ),
            _record("abbreviated", text, {"DOB": "1975"}),
        ],
        "Yom", "Kim", "was", "born", "1975", "and", "married", "Andrei",
    )

    assert dataset[0]["pii_positions"] == {"FULL_NAME": [0, 1], "DOB": [4]}
    assert dataset[1]["pii_positions"] == {"DOB": [4]}


def test_conditioned_privasis_prefixes_the_drawn_profile_and_keeps_document_coordinates(
    load_dataset, fixture_conditioning_profile
):
    """profile_prefix: the drawn profile's ids (closed by EOS) go before the
    document, labels ignore them, and spans stay where the document has them."""
    rows = [_record("allowed", "Contact ada@example.test at Acme", {"email": "ada@example.test"})]
    words = ("Contact", "ada@example.test", "at", "Acme")
    reference = load_dataset(rows, *words)[0]
    dataset = load_dataset(rows, *words, profile_prefix=True)
    sample = dataset[0]

    prefix = fixture_conditioning_profile["input_ids"]
    assert prefix[-1] == dataset.tokenizer.eos_token_id
    assert sample["profile_id"] == fixture_conditioning_profile["source_id"]
    assert sample["input_ids"] == [*prefix, *reference["input_ids"]]
    assert sample["labels"] == [-100] * len(prefix) + reference["labels"]
    assert reference["pii_positions"]["EMAIL"]
    assert sample["pii_positions"] == reference["pii_positions"]
