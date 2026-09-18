import json
from types import SimpleNamespace

import pytest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data import external_pii, pii_masking
from src.edit_regen.data.profiles.serialization import qwen_profile_ids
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
    monkeypatch, tmp_path, fixture_conditioning_profile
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

    # Only the unreadable record is dropped; the one annotating no PII is a
    # document to leave alone, which is an evaluation record.
    assert len(dataset) == 2
    assert dataset.source_record_count == 3
    assert dataset.skipped_record_count == 1
    assert dataset.record_kind_counts == {
        "targeted": 1, "untargeted_only": 0, "no_pii": 1
    }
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
    assert sample["profile_id"] == fixture_conditioning_profile["source_id"]
    assert sample["encoder_input_ids"] == fixture_conditioning_profile["encoder_input_ids"]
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


def _fixture_dataset(monkeypatch, tmp_path, **kwargs):
    fixture_path = tmp_path / "validation.jsonl"
    _write_fixture(fixture_path)
    monkeypatch.setattr(
        pii_masking, "hf_hub_download", lambda **_: str(fixture_path)
    )
    return pii_masking.AI4PrivacyEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
        dataset_name="fixture/ai4privacy",
        revision="fixture-revision",
        split="validation",
        data_file="validation.jsonl",
        **kwargs,
    )


def test_ai4privacy_keeps_documents_with_nothing_to_rewrite(monkeypatch, tmp_path):
    """The records a false-positive rate is measured on are evaluation records."""
    dataset = _fixture_dataset(monkeypatch, tmp_path, language="English")

    assert len(dataset) == 2
    assert dataset.record_kind_counts == {
        "targeted": 1, "untargeted_only": 0, "no_pii": 1
    }
    # Only the genuinely unreadable record is dropped, and the reason says so.
    assert dataset.skipped_reasons == {
        "malformed": 1, "language": 0, "not_selected": 0,
        "no_pii": 0, "untargeted_only": 0,
    }
    assert dataset.require_tokenized_pii is False

    negative = next(
        dataset[index]
        for index in range(len(dataset))
        if dataset.samples[index]["kind"] == "no_pii"
    )
    assert negative["pii_positions"] == {}
    assert all(
        label == dataset.copy_token_id for label in negative["labels"]
    )


def test_ai4privacy_keep_negatives_false_reproduces_the_old_benchmark(
    monkeypatch, tmp_path
):
    """The pre-negatives behaviour stays reachable, and is attributed per reason."""
    dataset = _fixture_dataset(
        monkeypatch, tmp_path, language="English", keep_negatives=False
    )

    assert len(dataset) == 1
    assert dataset.skipped_record_count == 2
    assert dataset.skipped_reasons["no_pii"] == 1
    assert dataset.skipped_reasons["malformed"] == 1
    assert dataset.record_kind_counts == {
        "targeted": 1, "untargeted_only": 0, "no_pii": 0
    }
    assert dataset.require_tokenized_pii is True


def _write_manifest(path, record_ids, **header):
    lines = [f"# {key}: {value}" for key, value in header.items()]
    lines.extend(record_ids)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_ai4privacy_manifest_pins_membership_including_negatives(
    monkeypatch, tmp_path
):
    manifest = tmp_path / "membership.txt"
    _write_manifest(
        manifest, ["valid", "empty"],
        dataset="fixture/ai4privacy", revision="fixture-revision",
        data_file="validation.jsonl", targeted_records=1, no_pii_records=1,
        untargeted_only_records=0,
    )
    dataset = _fixture_dataset(
        monkeypatch, tmp_path, record_manifest=str(manifest)
    )

    assert len(dataset) == 2
    assert [record["source_id"] for record in dataset.samples] == [
        "valid", "empty"
    ]
    assert dataset.keep_negatives is True
    assert dataset.record_kind_counts["no_pii"] == 1
    assert dataset.record_manifest_header["revision"] == "fixture-revision"


def test_ai4privacy_manifest_rejects_a_different_source_file(
    monkeypatch, tmp_path
):
    """Bare ids are only meaningful against the file they were collected from."""
    manifest = tmp_path / "membership.txt"
    _write_manifest(
        manifest, ["valid"],
        dataset="fixture/ai4privacy", revision="fixture-revision",
        data_file="some/other/file.jsonl",
    )
    with pytest.raises(ValueError, match="was built on data_file"):
        _fixture_dataset(monkeypatch, tmp_path, record_manifest=str(manifest))


def test_ai4privacy_manifest_requires_every_pinned_record(monkeypatch, tmp_path):
    manifest = tmp_path / "membership.txt"
    _write_manifest(
        manifest, ["valid", "bad-offset"],
        dataset="fixture/ai4privacy", revision="fixture-revision",
        data_file="validation.jsonl",
    )
    with pytest.raises(ValueError, match="absent or unparseable"):
        _fixture_dataset(monkeypatch, tmp_path, record_manifest=str(manifest))


def test_ai4privacy_manifest_refuses_to_be_resampled(monkeypatch, tmp_path):
    manifest = tmp_path / "membership.txt"
    _write_manifest(
        manifest, ["valid", "empty"],
        dataset="fixture/ai4privacy", revision="fixture-revision",
        data_file="validation.jsonl",
    )
    with pytest.raises(ValueError, match="num_samples would resample"):
        _fixture_dataset(
            monkeypatch, tmp_path, record_manifest=str(manifest), num_samples=1
        )


def test_ai4privacy_manifest_warns_when_the_taxonomy_moves(monkeypatch, tmp_path):
    """Membership holds; what a record is scored as does not have to."""
    manifest = tmp_path / "membership.txt"
    _write_manifest(
        manifest, ["valid", "empty"],
        dataset="fixture/ai4privacy", revision="fixture-revision",
        data_file="validation.jsonl", targeted_records=2, no_pii_records=0,
    )
    with pytest.warns(UserWarning, match="membership is unchanged"):
        dataset = _fixture_dataset(
            monkeypatch, tmp_path, record_manifest=str(manifest)
        )
    assert len(dataset) == 2
    assert dataset.record_kind_counts["targeted"] == 1


def test_ai4privacy_holdout_is_pinned_by_a_shipped_manifest():
    task = load_task_catalog()["ai4privacy_english_10k_holdout"]
    header, record_ids = pii_masking.read_membership_manifest(
        pii_masking.resolve_manifest_path(task["record_manifest"])
    )

    assert task["revision"] == pii_masking.PINNED_REVISION
    assert "num_samples" not in task
    assert header["dataset"] == task["dataset_name"]
    assert header["revision"] == task["revision"]
    assert header["data_file"] == task["data_file"]
    assert int(header["targeted_records"]) == 10000
    assert len(record_ids) == int(header["total_records"])
    # The point of the task: it holds documents with no edit in them.
    assert int(header["no_pii_records"]) > 0
    assert int(header["untargeted_only_records"]) > 0
    assert (
        int(header["targeted_records"])
        + int(header["untargeted_only_records"])
        + int(header["no_pii_records"])
        == len(record_ids)
    )


def test_ai4privacy_evaluation_tasks_are_pinned():
    tasks = load_task_catalog()
    english = tasks["ai4privacy_pii_masking_300k_english_validation"]
    holdout = tasks["ai4privacy_english_10k_holdout"]
    multilingual = tasks["ai4privacy_pii_masking_300k_validation"]

    assert english["revision"] == pii_masking.PINNED_REVISION
    assert english["data_file"].endswith("1english_openpii_8k.jsonl")
    assert holdout["revision"] == pii_masking.PINNED_REVISION
    assert holdout["split"] == "train"
    assert holdout["data_file"].endswith("1english_openpii_30k.jsonl")
    assert multilingual["revision"] == pii_masking.PINNED_REVISION
    assert len(multilingual["data_files"]) == 6
    # The positives-only holdout it replaces is gone: a task that drops the
    # documents `fpr` is measured on is not a benchmark anyone should reach for.
    assert "ai4privacy_pii_masking_300k_english_10k" not in tasks
    # No AI4Privacy task filters out a document with nothing to rewrite.
    assert not any(
        task.get("keep_negatives") is False
        for name, task in tasks.items()
        if name.startswith("ai4privacy")
    )


def test_ai4privacy_prefixes_the_pool_profile_for_the_text_conditioned_regen(
    monkeypatch, tmp_path, fixture_conditioning_profile
):
    """profile_prefix: the drawn pool row's Qwen ids (closed by EOS) go before the
    document, labels ignore them, positions stay in document coordinates, and
    nothing is tokenized for an encoder."""
    fixture_path = tmp_path / "validation.jsonl"
    _write_fixture(fixture_path)
    monkeypatch.setattr(
        pii_masking, "hf_hub_download", lambda **kwargs: str(fixture_path)
    )
    shared = dict(
        args=SimpleNamespace(), tokenizer=_regen_tokenizer(),
        dataset_name="fixture/ai4privacy", revision="fixture-revision",
        split="validation", data_file="validation.jsonl", language="English",
    )
    plain = pii_masking.AI4PrivacyEvalDataset(**shared)
    dataset = pii_masking.AI4PrivacyEvalDataset(profile_prefix=True, **shared)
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

    with pytest.raises(ValueError, match="not both"):
        pii_masking.AI4PrivacyEvalDataset(
            profile_prefix=True, encoder_tokenizer=_EncoderTokenizer(), **shared
        )


def test_the_pinned_conditioning_cohort_states_every_field_and_renders():
    """The cohort replaces a 21 GB pool cache, so its shape is the contract."""
    pinned = json.loads(
        external_pii.CONDITIONING_PROFILES_PATH.read_text(encoding="utf-8")
    )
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
    # Both halves of the pool are represented, and so are both address forms:
    # `street, number, postcode, city, country` and a bare `number street`.
    assert {profile["subset"] for profile in profiles} == {
        "profiles", "mockaroo_profiles"
    }
    assert len({profile["region"] for profile in profiles}) >= 10

    # Rendered exactly as a document's profile prefix is: one trailing EOS.
    tokenizer = _regen_tokenizer()
    ids = qwen_profile_ids(profiles[0], tokenizer, TEN_M_PROFILE_SCHEMA.keys)
    assert ids[-1] == tokenizer.eos_token_id
    assert tokenizer.eos_token_id not in ids[:-1]
