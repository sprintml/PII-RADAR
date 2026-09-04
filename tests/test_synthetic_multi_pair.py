import json
from collections import Counter
from types import SimpleNamespace

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data.pii_positions import PII_KEYS
from src.edit_regen.data.synthetic import cache, conditioned
from src.edit_regen.data.synthetic.generator import SyntheticPIIGenerator


def _regen_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[EOS]": 2,
        "[COPY]": 3,
    }
    for index in range(8):
        for prefix in ("name", "email", "phone", "ip", "card"):
            vocab[f"{prefix}{index}"] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.copy_token_id = tokenizer.convert_tokens_to_ids("[COPY]")
    return tokenizer


def _encoder_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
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


def _profiles(count: int = 5) -> dict[str, dict[str, str]]:
    return {
        f"profile-{index}": {
            "name": f"name{index}",
            "email": f"email{index}",
            "phone_number": f"phone{index}",
            "ip_address": f"ip{index}",
            "credit_card_number": f"card{index}",
            "sex": "female",
        }
        for index in range(count)
    }


TEMPLATE = "[NAME] [EMAIL] [PHONE] [IP] [CREDIT_CARD]"


def test_generator_builds_deterministic_disjoint_pairs_and_drops_odd_profile():
    generator = SyntheticPIIGenerator(
        _regen_tokenizer(), _profiles(), seed=123, prepare_pair_index=True
    )

    rows = generator.build_aligned_pairs(7, TEMPLATE, profile_batch_size=2)

    assert rows == generator.build_aligned_pairs(
        7, TEMPLATE, profile_batch_size=4
    )
    assert len(rows) == 2
    used_profile_ids = [
        profile_id
        for row in rows
        for profile_id in (row["input_profile_id"], row["label_profile_id"])
    ]
    assert len(used_profile_ids) == len(set(used_profile_ids)) == 4
    assert all(row["input_profile_id"] != row["label_profile_id"] for row in rows)
    assert all(len(row["input_ids"]) == len(row["labels"]) for row in rows)
    assert all(set(row["pii_positions"]) == set(PII_KEYS) for row in rows)
    assert all(row["source_index"] == 7 for row in rows)


def test_pairing_maximizes_valid_pairs_when_pii_values_are_duplicated():
    generator = SyntheticPIIGenerator(_regen_tokenizer(), _profiles(), seed=9)
    renderings = [
        {"profile_id": f"a-{index}", "used_values": ("a",)}
        for index in range(4)
    ]
    renderings.extend(
        [
            {"profile_id": "b", "used_values": ("b",)},
            {"profile_id": "c", "used_values": ("c",)},
        ]
    )

    pairs = generator._pair_compatible_renderings(
        index=3, renderings=renderings
    )

    assert len(pairs) == 2
    paired_ids = [record["profile_id"] for pair in pairs for record in pair]
    assert len(paired_ids) == len(set(paired_ids))
    assert all(source["used_values"] != target["used_values"] for source, target in pairs)


def test_multi_pair_cache_is_worker_stable_and_feeds_conditioned_cache(tmp_path):
    stories_path = tmp_path / "stories.json"
    profiles_path = tmp_path / "profiles.json"
    stories_path.write_text(
        json.dumps([{"template": TEMPLATE}, {"template": f"Story: {TEMPLATE}"}]),
        encoding="utf-8",
    )
    profiles_path.write_text(json.dumps(_profiles()), encoding="utf-8")
    tokenizer = _regen_tokenizer()

    first_path = tmp_path / "first"
    second_path = tmp_path / "second"
    first_manifest = cache.build_cache(
        tokenizer=tokenizer,
        stories_path=str(stories_path),
        profiles_path=str(profiles_path),
        cache_path=str(first_path),
        seed=123,
        profile_batch_size=2,
        workers=1,
    )
    second_manifest = cache.build_cache(
        tokenizer=tokenizer,
        stories_path=str(stories_path),
        profiles_path=str(profiles_path),
        cache_path=str(second_path),
        seed=123,
        profile_batch_size=3,
        workers=2,
    )
    first_rows = cache._ArrowRows(first_path / cache.CACHE_DATA_FILENAME)
    second_rows = cache._ArrowRows(second_path / cache.CACHE_DATA_FILENAME)

    assert first_manifest["algorithm"] == cache.CACHE_ALGORITHM
    assert first_manifest["pairing_policy"] == cache.PAIRING_POLICY
    assert first_manifest["story_count"] == 2
    assert first_manifest["record_count"] == 4
    assert second_manifest["record_count"] == first_manifest["record_count"]
    assert [first_rows[index] for index in range(len(first_rows))] == [
        second_rows[index] for index in range(len(second_rows))
    ]
    assert Counter(first_rows.column_values("source_index")) == {0: 2, 1: 2}

    dataset = cache.CachedSyntheticPIITextDataset(
        args=SimpleNamespace(),
        tokenizer=tokenizer,
        cache_path=str(first_path),
        stories_path=str(stories_path),
        profiles_path=str(profiles_path),
        seed=123,
    )
    assert len(dataset) == 4
    assert dataset[0]["pii_positions"] == dict(first_rows[0]["pii_positions"])

    encoder = _encoder_tokenizer()
    conditioned_path = tmp_path / "conditioned"
    conditioned_manifest = conditioned.build_profile_conditioned_cache(
        source_cache_path=first_path,
        cache_path=conditioned_path,
        profiles_path=profiles_path,
        qwen_tokenizer=tokenizer,
        encoder_tokenizer=encoder,
        tokenizer_batch_size=2,
    )
    conditioned_dataset = conditioned.CachedProfileConditionedSyntheticDataset(
        args=SimpleNamespace(),
        cache_path=str(conditioned_path),
        qwen_tokenizer=tokenizer,
        encoder_tokenizer=encoder,
        source_cache_path=str(first_path),
        profiles_path=str(profiles_path),
    )

    assert conditioned_manifest["record_count"] == len(first_rows) == 4
    assert len(conditioned_dataset) == 4
    assert conditioned_dataset[0]["pii_positions"] == dataset[0]["pii_positions"]
    assert conditioned_dataset[0]["encoder_input_ids"][0] == encoder.cls_token_id
    assert conditioned_dataset[0]["encoder_input_ids"][-1] == encoder.sep_token_id
