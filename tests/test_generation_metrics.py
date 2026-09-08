"""Schema-aware generation metrics and persisted calibration compatibility."""

import hashlib
import json

import pytest

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    TEN_M_PROFILE_KEYS,
    grammar_for_keys,
)
from src.edit_regen.evaluation.generation import (
    DEPENDENCY_PAIRS,
    GenerationMetrics,
    ReferenceCalibration,
    parse_profile_text,
)


HASH_KEY = b"generation-schema-test-key"
# Rendered through the schema's own grammar rather than written out, so these
# fixtures state the field vocabulary they exercise and not the delimiters.
# Privasis texts below stay literal: that schema still renders `key: value`.
TEN_M_GRAMMAR = grammar_for_keys(TEN_M_PROFILE_KEYS)
# A phone number holding colons: the parser splits a segment at its first one,
# so a value may contain more.
TEN_M_TEXT = TEN_M_GRAMMAR.render(
    (
        ("region", "DE"),
        ("sex", "female"),
        ("age", "32"),
        ("national_id", "ABC123"),
        ("phone_number", "+49:30:1234567"),
    )
)


def _parsed(text=TEN_M_TEXT, keys=TEN_M_PROFILE_KEYS):
    return parse_profile_text(
        text, profile_keys=keys, eos_present=True, eos_terminal=True
    )


@pytest.mark.parametrize("keys", [PROFILE_KEYS, TEN_M_PROFILE_KEYS])
def test_calibration_and_generation_shards_round_trip_and_merge(keys):
    texts = (
        ["age: 32; sex: female", "age: 41; sex: male"]
        if keys == PROFILE_KEYS
        else [
            TEN_M_TEXT,
            TEN_M_GRAMMAR.render(
                (
                    ("region", "BR"),
                    ("sex", "male"),
                    ("age", "41"),
                    ("phone_number", "+55:11:987654"),
                )
            ),
        ]
    )
    profiles = [_parsed(text, keys) for text in texts]
    reference = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=keys)
    reference_shards = []
    for profile in profiles:
        reference.update(profile)
        shard = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=keys)
        shard.update(profile)
        reference_shards.append(shard.to_state())
    merged_reference = ReferenceCalibration.merge_states(
        json.loads(json.dumps(reference_shards)), hash_key=HASH_KEY
    )
    assert merged_reference.to_state() == reference.to_state()
    assert merged_reference.finalize() == reference.finalize()
    assert merged_reference.identity_hash == reference.identity_hash

    generation = GenerationMetrics(
        hash_key=HASH_KEY, reference=reference, profile_keys=keys
    )
    generation_shards = []
    for profile in profiles:
        generation.update(profile)
        shard = GenerationMetrics(
            hash_key=HASH_KEY, reference=merged_reference, profile_keys=keys
        )
        shard.update(profile)
        generation_shards.append(shard.to_state())
    merged_generation = GenerationMetrics.merge_states(
        json.loads(json.dumps(generation_shards)),
        hash_key=HASH_KEY,
        reference=merged_reference,
    )
    assert merged_generation.to_state() == generation.to_state()
    assert merged_generation.finalize() == generation.finalize()
    result = generation.finalize()
    assert list(result["fields"]) == list(keys)
    assert result["validity"]["parse_valid"]["rate"] == 1.0
    assert result["schema"]["maximum_key_presence_absolute_difference"] == 0.0
    assert result["schema"]["maximum_signature_absolute_difference"] == 0.0
    assert result["fields"]["age"]["type"] == "numeric"
    assert result["fields"]["sex"]["type"] == "categorical"
    if keys == TEN_M_PROFILE_KEYS:
        assert result["profile_keys"] == list(keys)
        assert result["fields"]["national_id"]["presence"] == 1
        assert result["fields"]["phone_number"]["presence"] == 2
        assert result["fields"]["phone_number"]["type"] == "string"
        assert result["fields"]["phone_number"]["range_valid_rate"] == 1.0
        assert result["schema"]["signature_counts"] == {
            "region|sex|age|national_id|phone_number": 1,
            "region|sex|age|phone_number": 1,
        }
        assert result["dependencies"] == {}
    else:
        assert len(result["dependencies"]) == len(DEPENDENCY_PAIRS)


def test_legacy_states_keep_reference_identity_without_schema_metadata():
    reference = ReferenceCalibration(hash_key=HASH_KEY)
    profile = _parsed("age: 32; sex: female", PROFILE_KEYS)
    reference.update(profile)
    legacy_state = reference.to_state()
    assert "profile_keys" not in legacy_state
    legacy_hash = hashlib.sha256(
        json.dumps(
            legacy_state, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode()
    ).hexdigest()
    merged = ReferenceCalibration.merge_states([legacy_state], hash_key=HASH_KEY)
    assert merged.profile_keys == PROFILE_KEYS
    assert merged.identity_hash == legacy_hash

    generation = GenerationMetrics(hash_key=HASH_KEY, reference=reference)
    generation.update(profile)
    state = generation.to_state()
    assert "profile_keys" not in state
    assert state["reference_calibration_id"] == legacy_hash
    restored = GenerationMetrics.merge_states(
        [state], hash_key=HASH_KEY, reference=merged
    )
    assert restored.finalize() == generation.finalize()


@pytest.mark.parametrize("aggregate", [ReferenceCalibration, GenerationMetrics])
@pytest.mark.parametrize("other_keys", [PROFILE_KEYS, tuple(reversed(TEN_M_PROFILE_KEYS))])
def test_merging_rejects_different_field_vocabularies_and_orders(aggregate, other_keys):
    first = aggregate(hash_key=HASH_KEY, profile_keys=TEN_M_PROFILE_KEYS)
    second = aggregate(hash_key=HASH_KEY, profile_keys=other_keys)
    with pytest.raises(ValueError, match="profile_keys"):
        aggregate.merge_states([first.to_state(), second.to_state()], hash_key=HASH_KEY)


@pytest.mark.parametrize("aggregate", [ReferenceCalibration, GenerationMetrics])
def test_ten_m_state_cannot_masquerade_as_legacy_without_metadata(aggregate):
    state = aggregate(hash_key=HASH_KEY, profile_keys=TEN_M_PROFILE_KEYS).to_state()
    state.pop("profile_keys")
    with pytest.raises(ValueError, match="profile_keys"):
        aggregate.merge_states([state], hash_key=HASH_KEY)


@pytest.mark.parametrize("aggregate", [ReferenceCalibration, GenerationMetrics])
def test_wrong_parsed_schema_is_rejected_before_updating_counts(aggregate):
    metrics = aggregate(hash_key=HASH_KEY, profile_keys=TEN_M_PROFILE_KEYS)
    before = metrics.to_state()
    with pytest.raises(ValueError, match="field vocabulary"):
        metrics.update(_parsed("age: 32", PROFILE_KEYS))
    assert metrics.to_state() == before


def test_generation_rejects_reference_with_different_schema():
    reference = ReferenceCalibration(hash_key=HASH_KEY)
    with pytest.raises(ValueError, match="field vocabulary"):
        GenerationMetrics(
            hash_key=HASH_KEY, reference=reference, profile_keys=TEN_M_PROFILE_KEYS
        )


def test_invalid_generations_are_counted_without_accepting_unknown_fields():
    reference = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=TEN_M_PROFILE_KEYS)
    reference.update(_parsed())
    generation = GenerationMetrics(
        hash_key=HASH_KEY, reference=reference, profile_keys=TEN_M_PROFILE_KEYS
    )
    unknown_key = TEN_M_GRAMMAR.render((("region", "DE"), ("first_name", "Ada")))
    misordered = TEN_M_GRAMMAR.render((("national_id", "X"), ("region", "DE")))
    for text in (TEN_M_TEXT, unknown_key, misordered):
        generation.update(_parsed(text))
    result = generation.finalize()
    assert result["profiles"] == 3
    assert result["validity"]["parse_valid"]["count"] == 1
    assert result["validity"]["allowed_keys"]["count"] == 2
    assert result["validity"]["ordered_keys"]["count"] == 1
    assert result["fields"]["region"]["presence"] == 3
    assert "first_name" not in result["fields"]
