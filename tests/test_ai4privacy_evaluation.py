import json
from types import SimpleNamespace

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
    dataset = pii_masking.AI4PrivacyEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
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
    # Unconditioned: no profile is drawn and the row is the document alone.
    assert "profile_id" not in sample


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
        "malformed": 1, "language": 0, "no_pii": 0, "untargeted_only": 0,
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


def test_ai4privacy_evaluation_tasks_are_pinned():
    tasks = load_task_catalog()
    english = tasks["ai4privacy_pii_masking_300k_english_validation"]
    multilingual = tasks["ai4privacy_pii_masking_300k_validation"]

    assert english["revision"] == pii_masking.PINNED_REVISION
    assert english["data_file"].endswith("1english_openpii_8k.jsonl")
    assert multilingual["revision"] == pii_masking.PINNED_REVISION
    assert len(multilingual["data_files"]) == 6
    # The positives-only holdout is gone: a task that drops the documents `fpr`
    # is measured on is not a benchmark anyone should reach for. So is the
    # frozen holdout drawn from the train split, which is training data now.
    assert "ai4privacy_pii_masking_300k_english_10k" not in tasks
    assert "ai4privacy_english_10k_holdout" not in tasks
    # No AI4Privacy task reads the train split.
    assert all(
        task.get("split") == "validation"
        for name, task in tasks.items()
        if name.startswith("ai4privacy")
    )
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


def test_a_several_profile_prefix_leads_with_the_one_profile_draw(monkeypatch, tmp_path):
    """prefix_profiles: the one-profile draw first, distinct distractors after it,
    one per line and closed by one EOS."""
    from src.edit_regen.data.profiles.serialization import qwen_profiles_ids

    fixture_path = tmp_path / "validation.jsonl"
    _write_fixture(fixture_path)
    monkeypatch.setattr(
        pii_masking, "hf_hub_download", lambda **kwargs: str(fixture_path)
    )
    tokenizer = _regen_tokenizer()
    shared = dict(
        args=SimpleNamespace(), tokenizer=tokenizer, profile_prefix=True,
        dataset_name="fixture/ai4privacy", revision="fixture-revision",
        split="validation", data_file="validation.jsonl", language="English",
    )
    one = pii_masking.AI4PrivacyEvalDataset(**shared)[0]
    dataset = pii_masking.AI4PrivacyEvalDataset(prefix_profiles=4, **shared)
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


def test_a_benchmaxx_run_scores_usernames_as_edits_on_its_own_profile(monkeypatch, tmp_path):
    """The run's mixture makes USERNAME an edit, and conditions on its schema."""
    from src.edit_regen.data.contracts import BENCHMAXX_PROFILE_SCHEMA

    text = "Email ada at bob"
    rows = [{"id": "u", "language": "English", "source_text": text, "privacy_mask": [
        {"value": "ada", "start": 6, "end": 9, "label": "USERNAME"},
        {"value": "bob", "start": 13, "end": 16, "label": "TIME"},
    ]}]
    fixture_path = tmp_path / "validation.jsonl"
    fixture_path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(pii_masking, "hf_hub_download", lambda **kwargs: str(fixture_path))

    def load(mixture):
        return pii_masking.AI4PrivacyEvalDataset(
            args=SimpleNamespace(mixture=mixture), tokenizer=_regen_tokenizer(),
            dataset_name="fixture/ai4privacy", revision="fixture-revision",
            split="validation", data_file="validation.jsonl", language="English",
        )

    v7, benchmaxx = load("v7"), load("benchmaxx")
    assert v7.record_kind_counts["untargeted_only"] == 1
    assert benchmaxx.record_kind_counts["targeted"] == 1
    assert "USERNAME" in benchmaxx.targeted_pii_types
    assert "USERNAME" not in v7.targeted_pii_types
    sample = benchmaxx[0]
    username = sample["pii_positions"]["USERNAME"]
    assert username and all(sample["labels"][p] == sample["input_ids"][p] for p in username)
    assert all(v7[0]["labels"][p] == v7.copy_token_id for p in username)
    # Conditioned on the benchmaxx cohort, in the benchmaxx schema.
    assert benchmaxx.conditioning_profile_fields == BENCHMAXX_PROFILE_SCHEMA.keys
    assert benchmaxx.conditioning_profiles_path.endswith("conditioning_profiles_benchmaxx.json")
    assert v7.conditioning_profiles_path.endswith("conditioning_profiles.json")
    assert {"username"} <= set(benchmaxx._required_fields({"USERNAME": [(6, 9)]}))
