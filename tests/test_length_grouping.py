import json
from types import SimpleNamespace

import pyarrow as pa
import pytest
from datasets import Dataset as HFDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from torch.utils.data import (
    ConcatDataset,
    Dataset,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.profiles import paired as privasis_profile_pairs
from src.edit_regen.data.profiles import reconstruction as privasis_profiles
from src.edit_regen.data.profiles.reconstruction import CachedPrivasisProfileDataset
from src.edit_regen.data.synthetic import cache as synthetic_pii_cache
from src.edit_regen.data.synthetic.cache import CachedSyntheticPIITextDataset
from src.edit_regen.trainer.profile_encoding import ProfileEncodingTrainer
from src.edit_regen.trainer.regen import ReGenTrainer
from src.edit_regen.trainer.sampling import PrecomputedLengthGroupedSampler


def test_cache_records_sequence_length():
    record = {
        "input_ids": [1, 2, 3],
        "labels": [4, 5, 6],
        "pii_positions": {"name": [0]},
    }

    assert synthetic_pii_cache._validate_uint32_tokens(record) is record
    assert record["length"] == 3
    assert synthetic_pii_cache._arrow_schema().field("length").type == pa.uint32()
    assert pa.types.is_map(
        synthetic_pii_cache._arrow_schema().field("pii_positions").type
    )

    with pytest.raises(ValueError, match="equal lengths"):
        synthetic_pii_cache._validate_uint32_tokens(
            {"input_ids": [1, 2], "labels": [3], "pii_positions": {}}
        )


def _profile_tokenizer():
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[EOS]": 2,
                "42": 3,
                "Ada": 4,
                "ada@example.com": 5,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )


def _encoder_tokenizer():
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "age": 4,
                "Ada": 5,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def _write_empty_privasis_profile_cache(cache_path, tokenizer):
    cache_path.mkdir()
    split_metadata = {}
    for split, filename in privasis_profiles.CACHE_DATA_FILENAMES.items():
        with pa.OSFile(str(cache_path / filename), "wb") as sink:
            with pa.ipc.new_stream(
                sink, privasis_profiles._arrow_schema()
            ):
                pass
        split_metadata[split] = {"filename": filename, "record_count": 0}

    manifest = {
        "complete": True,
        "schema_version": privasis_profiles.CACHE_SCHEMA_VERSION,
        "algorithm": privasis_profiles.CACHE_ALGORITHM,
        "dataset": {
            "name": privasis_profiles.DATASET_NAME,
            "config": privasis_profiles.DATASET_CONFIG,
            "source_split": privasis_profiles.SOURCE_SPLIT,
        },
        "profile_keys": list(privasis_profiles.PROFILE_KEYS),
        "profile_serialization": privasis_profiles.PROFILE_SERIALIZATION,
        "tokenizer_fingerprint": synthetic_pii_cache.tokenizer_fingerprint(
            tokenizer
        ),
        "splits": split_metadata,
    }
    manifest_path = cache_path / privasis_profiles.CACHE_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest


def test_privasis_profile_plain_text_format_is_canonical():
    profile = {
        "profile": {
            "unknown": "ignored",
            "first_name": "Ada",
            "age": 42,
            "email": "ada@example.com",
            "date_of_birth": None,
        }
    }
    assert privasis_profiles.format_profile(json.dumps(profile)) == (
        "age: 42; email: ada@example.com; first_name: Ada"
    )
    assert "[" not in privasis_profiles.format_profile(profile)

    with pytest.raises(ValueError, match="must be scalar"):
        privasis_profiles.format_profile({"profile": {"age": [42]}})
    with pytest.raises(ValueError, match="no non-empty allowed fields"):
        privasis_profiles.format_profile({"profile": {"unknown": "ignored"}})


def test_profile_tokenization_annotates_plain_keys_values_and_syntax():
    result = privasis_profiles._tokenize_profile_batch(
        {
            "_source_index": [7],
            "id": ["profile-7"],
            "profile": [
                json.dumps(
                    {
                        "profile": {
                            "age": 42,
                            "email": "ada@example.com",
                            "first_name": "Ada",
                        }
                    }
                )
            ],
        },
        tokenizer=_profile_tokenizer(),
    )

    input_ids = result["input_ids"][0]
    roles = result["profile_token_roles"][0]
    field_ids = result["profile_field_ids"][0]
    assert len(input_ids) == len(roles) == len(field_ids)
    assert roles[-1] == privasis_profiles.PROFILE_TOKEN_ROLE_OTHER
    assert field_ids[-1] == privasis_profiles.PROFILE_NO_FIELD_ID
    assert {
        field_id
        for role, field_id in zip(roles, field_ids)
        if role == privasis_profiles.PROFILE_TOKEN_ROLE_KEY
    } == {0, 3, 5}
    assert {
        field_id
        for role, field_id in zip(roles, field_ids)
        if role == privasis_profiles.PROFILE_TOKEN_ROLE_VALUE
    } == {0, 3, 5}
    assert all(
        field_id == privasis_profiles.PROFILE_NO_FIELD_ID
        for role, field_id in zip(roles, field_ids)
        if role == privasis_profiles.PROFILE_TOKEN_ROLE_OTHER
    )


def test_privasis_cache_builds_deterministic_splits_and_loads(monkeypatch, tmp_path):
    source = HFDataset.from_dict(
        {
            "id": [f"profile-{index}" for index in range(10)],
            "profile": [
                json.dumps(
                    {
                        "profile": {
                            "first_name": "Ada",
                            "age": index,
                            "unknown": "ignored",
                        }
                    }
                )
                for index in range(10)
            ],
            "record": ["unused"] * 10,
        }
    )
    calls = []

    def fake_load_dataset(name, config, split):
        calls.append((name, config, split))
        return source

    monkeypatch.setattr(privasis_profiles, "load_dataset", fake_load_dataset)
    first_path = tmp_path / "first"
    second_path = tmp_path / "second"
    first_manifest = privasis_profiles.build_privasis_profile_cache(
        tokenizer=_profile_tokenizer(),
        cache_path=str(first_path),
        workers=1,
        map_batch_size=3,
    )
    second_manifest = privasis_profiles.build_privasis_profile_cache(
        tokenizer=_profile_tokenizer(),
        cache_path=str(second_path),
        workers=1,
        map_batch_size=4,
    )

    assert calls == [
        ("nvidia/Privasis-Zero", "corpus", "train"),
        ("nvidia/Privasis-Zero", "corpus", "train"),
    ]
    assert first_manifest["splits"]["train"]["record_count"] == 9
    assert first_manifest["splits"]["validation"]["record_count"] == 1
    assert first_manifest["profile_keys"] == list(privasis_profiles.PROFILE_KEYS)
    assert first_manifest["profile_serialization"] == (
        privasis_profiles.PROFILE_SERIALIZATION
    )

    train = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        tokenizer=None,
        cache_path=str(first_path),
        split="train",
        num_samples=2,
        n_duplicates=2,
    )
    validation = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        tokenizer=None,
        cache_path=str(first_path),
        split="validation",
    )
    second_train = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        cache_path=str(second_path),
        split="train",
    )
    second_validation = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        cache_path=str(second_path),
        split="validation",
    )

    assert len(train) == 4
    assert train.sequence_lengths[:2] == train.sequence_lengths[2:]
    assert set(train[0]) == {
        "source_index",
        "source_id",
        "input_ids",
        "profile_token_roles",
        "profile_field_ids",
    }
    assert len(train[0]["profile_token_roles"]) == len(train[0]["input_ids"])
    assert len(train[0]["profile_field_ids"]) == len(train[0]["input_ids"])
    assert len(validation) == 1
    first_membership = {
        "train": {
            CachedPrivasisProfileDataset(
                args=SimpleNamespace(), cache_path=str(first_path), split="train"
            )[index]["source_index"]
            for index in range(9)
        },
        "validation": {validation[0]["source_index"]},
    }
    second_membership = {
        "train": {
            second_train[index]["source_index"]
            for index in range(len(second_train))
        },
        "validation": {
            second_validation[index]["source_index"]
            for index in range(len(second_validation))
        },
    }
    assert first_membership == second_membership
    assert first_membership["train"].isdisjoint(first_membership["validation"])
    assert first_membership["train"] | first_membership["validation"] == set(
        range(10)
    )


def test_privasis_cache_requires_fast_tokenizer(tmp_path):
    with pytest.raises(ValueError, match="fast tokenizer"):
        privasis_profiles.build_privasis_profile_cache(
            tokenizer=SimpleNamespace(is_fast=False),
            cache_path=str(tmp_path / "profiles"),
        )


def test_paired_profile_cache_preserves_qwen_targets_and_native_special_tokens(
    monkeypatch, tmp_path
):
    source = HFDataset.from_dict(
        {
            "id": [f"profile-{index}" for index in range(10)],
            "profile": [
                json.dumps({"profile": {"age": index, "first_name": "Ada"}})
                for index in range(10)
            ],
        }
    )
    monkeypatch.setattr(
        privasis_profiles,
        "load_dataset",
        lambda name, config, split: source,
    )
    qwen = _profile_tokenizer()
    encoder = _encoder_tokenizer()
    qwen_path = tmp_path / "qwen"
    paired_path = tmp_path / "paired"
    privasis_profiles.build_privasis_profile_cache(
        tokenizer=qwen,
        cache_path=str(qwen_path),
        workers=1,
    )
    manifest = privasis_profile_pairs.build_paired_profile_cache(
        qwen_cache_path=qwen_path,
        cache_path=paired_path,
        qwen_tokenizer=qwen,
        encoder_tokenizer=encoder,
        max_records_per_split=2,
    )
    paired = privasis_profile_pairs.CachedPairedPrivasisProfileDataset(
        args=SimpleNamespace(),
        cache_path=str(paired_path),
        split="train",
        tokenizer=qwen,
        encoder_tokenizer=encoder,
    )
    legacy = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        cache_path=str(qwen_path),
        split="train",
        tokenizer=qwen,
        num_samples=2,
    )

    assert manifest["qwen_revision"] == privasis_profile_pairs.QWEN_REVISION
    assert manifest["encoder_revision"] == (
        privasis_profile_pairs.MODERNBERT_REVISION
    )
    assert len(paired) == 2
    assert paired[0]["input_ids"] == legacy[0]["input_ids"]
    assert paired[0]["profile_token_roles"] == legacy[0]["profile_token_roles"]
    assert paired[0]["encoder_input_ids"][0] == encoder.cls_token_id
    assert paired[0]["encoder_input_ids"][-1] == encoder.sep_token_id
    assert paired[0]["source_id"] == legacy[0]["source_id"]

    changed = _encoder_tokenizer()
    changed.add_tokens(["fingerprint-change"])
    with pytest.raises(RuntimeError, match="fingerprint"):
        privasis_profile_pairs.CachedPairedPrivasisProfileDataset(
            args=SimpleNamespace(),
            cache_path=str(paired_path),
            split="train",
            tokenizer=qwen,
            encoder_tokenizer=changed,
        )


def test_privasis_cache_validates_the_live_tokenizer(tmp_path):
    tokenizer = _profile_tokenizer()
    manifest_path, manifest = _write_empty_privasis_profile_cache(
        tmp_path / "profiles", tokenizer
    )

    dataset = CachedPrivasisProfileDataset(
        args=SimpleNamespace(),
        tokenizer=tokenizer,
        cache_path=str(tmp_path / "profiles"),
        split="train",
    )
    assert len(dataset) == 0

    changed_tokenizer = _profile_tokenizer()
    changed_tokenizer.add_tokens(["fingerprint-change"])
    with pytest.raises(RuntimeError, match="fingerprint does not match"):
        CachedPrivasisProfileDataset(
            args=SimpleNamespace(),
            tokenizer=changed_tokenizer,
            cache_path=str(tmp_path / "profiles"),
            split="train",
        )

    manifest["schema_version"] = 1
    manifest.pop("profile_serialization")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="schema_version"):
        CachedPrivasisProfileDataset(
            args=SimpleNamespace(),
            tokenizer=tokenizer,
            cache_path=str(tmp_path / "profiles"),
            split="train",
        )

    # Tokenizer-free construction remains available to cache-inspection callers.
    manifest["schema_version"] = privasis_profiles.CACHE_SCHEMA_VERSION
    manifest["profile_serialization"] = privasis_profiles.PROFILE_SERIALIZATION
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert len(
        CachedPrivasisProfileDataset(
            args=SimpleNamespace(),
            tokenizer=None,
            cache_path=str(tmp_path / "profiles"),
            split="train",
        )
    ) == 0


def test_cached_dataset_exposes_lengths_in_index_order(monkeypatch, tmp_path):
    (tmp_path / synthetic_pii_cache.CACHE_DATA_FILENAME).touch()
    records = [
        {
            "source_index": index,
            "input_profile_id": f"input-{index}",
            "label_profile_id": f"label-{index}",
            "length": length,
            "input_ids": list(range(length)),
            "labels": list(range(length)),
            "pii_positions": {"name": [0]},
        }
        for index, length in enumerate((2, 5, 3))
    ]

    class FakeArrowRows:
        column_names = list(records[0])

        def __init__(self, path):
            del path

        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            return records[index]

        def column_values(self, name, stop=None):
            return [record[name] for record in records[:stop]]

    monkeypatch.setattr(synthetic_pii_cache, "_ArrowRows", FakeArrowRows)
    monkeypatch.setattr(
        CachedSyntheticPIITextDataset,
        "_load_and_validate_manifest",
        lambda self, **kwargs: {"record_count": len(records)},
    )

    dataset = CachedSyntheticPIITextDataset(
        args=SimpleNamespace(),
        tokenizer=SimpleNamespace(copy_token_id=42),
        cache_path=str(tmp_path),
        stories_path="stories.json",
        profiles_path="profiles.json",
        num_samples=2,
        n_duplicates=2,
    )

    assert len(dataset) == 4
    assert dataset.sequence_lengths == (2, 5, 2, 5)
    assert "length" not in dataset[0]
    assert dataset[0]["pii_positions"] == {"name": [0]}

    empty_dataset = CachedSyntheticPIITextDataset(
        args=SimpleNamespace(),
        tokenizer=SimpleNamespace(copy_token_id=42),
        cache_path=str(tmp_path),
        stories_path="stories.json",
        profiles_path="profiles.json",
        num_samples=0,
        n_duplicates=2,
    )
    assert len(empty_dataset) == 0
    assert empty_dataset.sequence_lengths == ()


class _MetadataDataset(Dataset):
    def __init__(self, lengths):
        self.sequence_lengths = tuple(lengths)
        self.item_reads = 0

    def __len__(self):
        return len(self.sequence_lengths)

    def __getitem__(self, index):
        self.item_reads += 1
        return {"input_ids": [0] * self.sequence_lengths[index]}


def test_sampler_reads_concat_metadata_without_loading_examples():
    first = _MetadataDataset([7, 2])
    second = _MetadataDataset([5, 3])
    dataset = ConcatDataset([first, second])

    sampler = PrecomputedLengthGroupedSampler(batch_size=2, dataset=dataset)

    assert sampler.lengths == [7, 2, 5, 3]
    assert first.item_reads == second.item_reads == 0
    assert sorted(sampler) == list(range(len(dataset)))


def test_sampler_falls_back_to_transformers_length_inference():
    class PlainDataset(Dataset):
        examples = ([0, 1, 2], [0])

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            return {"input_ids": self.examples[index]}

    sampler = PrecomputedLengthGroupedSampler(
        batch_size=2,
        dataset=PlainDataset(),
        model_input_name="input_ids",
    )

    assert sampler.lengths == [3, 1]


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_only_replace_grouped_sampler(trainer_class):
    dataset = _MetadataDataset([4, 1])
    trainer = object.__new__(trainer_class)
    trainer.args = SimpleNamespace(
        train_sampling_strategy="group_by_length",
        train_batch_size=2,
        gradient_accumulation_steps=3,
    )
    trainer.processing_class = SimpleNamespace(model_input_names=["input_ids"])

    sampler = trainer._get_train_sampler(dataset)
    assert isinstance(sampler, PrecomputedLengthGroupedSampler)
    assert sampler.batch_size == 6

    trainer.args.train_sampling_strategy = "random"
    assert isinstance(trainer._get_train_sampler(dataset), RandomSampler)

    trainer.args.train_sampling_strategy = "sequential"
    assert isinstance(trainer._get_train_sampler(dataset), SequentialSampler)

    trainer.args.train_sampling_strategy = "unsupported"
    assert isinstance(trainer._get_train_sampler(dataset), RandomSampler)


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_resolve_omitted_dataset_for_grouped_sampler(trainer_class):
    dataset = _MetadataDataset([4, 1])
    trainer = object.__new__(trainer_class)
    trainer.train_dataset = dataset
    trainer.args = SimpleNamespace(
        train_sampling_strategy="group_by_length",
        train_batch_size=2,
        gradient_accumulation_steps=3,
    )
    trainer.processing_class = SimpleNamespace(model_input_names=["input_ids"])

    sampler = trainer._get_train_sampler()

    assert isinstance(sampler, PrecomputedLengthGroupedSampler)
    assert sampler.lengths == [4, 1]


@pytest.mark.parametrize("trainer_class", [ReGenTrainer, ProfileEncodingTrainer])
def test_trainers_delegate_unsized_grouping_to_transformers(trainer_class):
    class UnsizedDataset(IterableDataset):
        def __iter__(self):
            yield {"input_ids": [0]}

    trainer = object.__new__(trainer_class)
    trainer.args = SimpleNamespace(train_sampling_strategy="group_by_length")

    assert trainer._get_train_sampler(UnsizedDataset()) is None
