"""The AI4Privacy PII-masking evaluation corpus (`data.pii_masking`).

Covers record filtering (malformed rows are dropped, documents with nothing to
rewrite are kept), span alignment, the optional profile prefix, the pinned
conditioning cohort, and the pinned evaluation tasks.
"""

import json
from types import SimpleNamespace

import pytest

from src.edit_regen.data import external_pii, pii_masking
from src.edit_regen.data.contracts import (
    PII_TAXONOMY_FIELDS,
    TEN_M_PROFILE_SCHEMA,
)
from src.edit_regen.data.profiles.serialization import qwen_profile_ids, qwen_profiles_ids
from src.edit_regen.data.registry import load_task_catalog
from tests.support.tokenizers import regen_tokenizer

_TEXT = "Email ada@example.test at 10:30."
_EMAIL = "ada@example.test"
_TIME = "10:30"


def _mask(value, start, label):
    return {"value": value, "start": start, "end": start + len(value), "label": label}


# A readable record, one annotating nothing, and one whose offsets miss their value.
_ROWS = [
    {
        "id": "valid",
        "language": "English",
        "set": "validation",
        "source_text": _TEXT,
        "privacy_mask": [
            _mask(_TIME, _TEXT.index(_TIME), "TIME"),
            _mask(_EMAIL, _TEXT.index(_EMAIL), "EMAIL"),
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
            {"value": "not-the-source-span", "start": 6, "end": 22, "label": "EMAIL"}
        ],
    },
]


@pytest.fixture
def tokenizer():
    return regen_tokenizer("Email", "at")


@pytest.fixture
def load_dataset(tmp_path, tokenizer, write_jsonl, serve_hub_file):
    """Build an `AI4PrivacyEvalDataset` over `rows` (default: the three-row fixture)."""

    def load(rows=_ROWS, args=None, **kwargs):
        path = tmp_path / "validation.jsonl"
        write_jsonl(path, rows)
        serve_hub_file(pii_masking, path)
        options = dict(
            args=args or SimpleNamespace(),
            tokenizer=tokenizer,
            dataset_name="fixture/ai4privacy",
            revision="fixture-revision",
            split="validation",
            data_file="validation.jsonl",
            language="English",
        )
        return pii_masking.AI4PrivacyEvalDataset(**{**options, **kwargs})

    return load


def test_ai4privacy_dataset_preserves_types_and_edits_only_the_targeted_ones(load_dataset):
    dataset = load_dataset()

    # Only the unreadable record is dropped; the one annotating no PII is a
    # document to leave alone, which is an evaluation record.
    assert len(dataset) == 2
    assert dataset.source_record_count == 3
    assert dataset.skipped_record_count == 1
    assert dataset.record_kind_counts == {"targeted": 1, "untargeted_only": 0, "no_pii": 1}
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
    assert dataset.conditioning_profile_serialization == TEN_M_PROFILE_SCHEMA.serialization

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
    # Unconditioned: no profile is drawn and the row is the document alone.
    assert "profile_id" not in sample


def test_ai4privacy_num_samples_stops_after_requested_valid_rows(load_dataset):
    dataset = load_dataset(num_samples=1)

    assert len(dataset) == 1
    assert dataset.source_record_count == 1
    assert dataset.skipped_record_count == 0
    assert "encoder_input_ids" not in dataset[0]


def test_ai4privacy_keeps_documents_with_nothing_to_rewrite(load_dataset):
    """The records a false-positive rate is measured on are evaluation records."""
    dataset = load_dataset()

    assert len(dataset) == 2
    # Only the genuinely unreadable record is dropped, and the reason says so.
    assert dataset.skipped_reasons == {
        "malformed": 1, "language": 0, "no_pii": 0, "untargeted_only": 0,
    }
    assert dataset.require_tokenized_pii is False

    negative = next(
        dataset[index]
        for index in range(len(dataset))
        if dataset.samples[index]["kind"] == "no_pii"
    )
    assert negative["pii_positions"] == {}
    assert all(label == dataset.copy_token_id for label in negative["labels"])


def test_ai4privacy_keep_negatives_false_drops_documents_with_nothing_to_rewrite(load_dataset):
    """The positives-only behavior stays reachable, and is attributed per reason."""
    dataset = load_dataset(keep_negatives=False)

    assert len(dataset) == 1
    assert dataset.skipped_record_count == 2
    assert dataset.skipped_reasons["no_pii"] == 1
    assert dataset.skipped_reasons["malformed"] == 1
    assert dataset.record_kind_counts == {"targeted": 1, "untargeted_only": 0, "no_pii": 0}
    assert dataset.require_tokenized_pii is True


def test_ai4privacy_evaluation_tasks_are_pinned():
    tasks = load_task_catalog()
    english = tasks["ai4privacy_pii_masking_300k_english_validation"]
    multilingual = tasks["ai4privacy_pii_masking_300k_validation"]

    assert english["revision"] == pii_masking.PINNED_REVISION
    assert english["data_file"].endswith("1english_openpii_8k.jsonl")
    assert multilingual["revision"] == pii_masking.PINNED_REVISION
    assert len(multilingual["data_files"]) == 6
    # A task that drops the documents `fpr` is measured on is not a benchmark,
    # and the holdout drawn from the train split is training data now.
    assert "ai4privacy_pii_masking_300k_english_10k" not in tasks
    assert "ai4privacy_english_10k_holdout" not in tasks
    ai4privacy_tasks = {
        name: task for name, task in tasks.items() if name.startswith("ai4privacy")
    }
    # No task reads the train split or filters out a document with nothing to rewrite.
    assert all(task.get("split") == "validation" for task in ai4privacy_tasks.values())
    assert not any(task.get("keep_negatives") is False for task in ai4privacy_tasks.values())


def test_ai4privacy_prefixes_the_pool_profile_for_the_text_conditioned_regen(
    load_dataset, fixture_conditioning_profile
):
    """profile_prefix: the drawn pool row's Qwen ids (closed by EOS) go before the
    document, labels ignore them, positions stay in document coordinates, and
    nothing is tokenized for an encoder."""
    plain = load_dataset()
    dataset = load_dataset(profile_prefix=True)
    assert dataset.profile_prefix and not plain.profile_prefix

    reference, sample = plain[0], dataset[0]
    prefix = fixture_conditioning_profile["input_ids"]
    assert prefix[-1] == dataset.tokenizer.eos_token_id
    assert sample["input_ids"] == [*prefix, *reference["input_ids"]]
    assert sample["labels"] == [-100] * len(prefix) + reference["labels"]
    assert sample["pii_positions"] == reference["pii_positions"]
    assert sample["profile_id"] == fixture_conditioning_profile["source_id"]
    assert not any(key.startswith("encoder_") for key in sample)
    assert "profile_id" not in reference


def test_a_several_profile_prefix_leads_with_the_one_profile_draw(load_dataset, tokenizer):
    """prefix_profiles: the one-profile draw first, distinct distractors after it,
    one per line and closed by one EOS."""
    one = load_dataset(profile_prefix=True)[0]
    dataset = load_dataset(profile_prefix=True, prefix_profiles=4)
    four = dataset[0]
    identities = four["profile_id"].split("|")
    assert len(set(identities)) == 4 and identities[0] == one["profile_id"]
    length = four["labels"].count(-100)
    assert four["input_ids"].index(tokenizer.eos_token_id) == length - 1
    cohort = {entry["source_id"]: entry["profile"] for entry in dataset._conditioning_profiles()}
    assert four["input_ids"][:length] == qwen_profiles_ids(
        [cohort[identity] for identity in identities], tokenizer,
        dataset.conditioning_profile_fields)
    single = one["labels"].count(-100)
    assert four["input_ids"][length:] == one["input_ids"][single:]
    assert dataset[0]["profile_id"] == four["profile_id"]


def test_the_pinned_conditioning_cohort_states_every_field_and_renders(tokenizer):
    """The cohort replaces a 21 GB pool cache, so its shape is the contract."""
    pinned = json.loads(external_pii.CONDITIONING_PROFILES_PATH.read_text(encoding="utf-8"))
    assert tuple(pinned["keys"]) == TEN_M_PROFILE_SCHEMA.keys
    assert pinned["schema"] == TEN_M_PROFILE_SCHEMA.name
    profiles = pinned["profiles"]
    assert len(profiles) >= 128
    # Every one states every field, so a record can never fail to find a target
    # whatever its annotation asks the editor to write.
    for profile in profiles:
        missing = [key for key in pinned["keys"] if not str(profile.get(key) or "")]
        assert not missing, f"{profile['source_id']} states no {missing}"
    assert len({profile["source_id"] for profile in profiles}) == len(profiles)
    # Both halves of the pool are represented, and so are many regions.
    assert {profile["subset"] for profile in profiles} == {"profiles", "mockaroo_profiles"}
    assert len({profile["region"] for profile in profiles}) >= 10

    # Rendered exactly as a document's profile prefix is: one trailing EOS.
    ids = qwen_profile_ids(profiles[0], tokenizer, TEN_M_PROFILE_SCHEMA.keys)
    assert ids[-1] == tokenizer.eos_token_id
    assert tokenizer.eos_token_id not in ids[:-1]
