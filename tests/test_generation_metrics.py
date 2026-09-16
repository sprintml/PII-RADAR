"""Schema-aware generation metrics over the ten_m vocabulary and their persisted states."""

import json

import pytest

from src.edit_regen.data.contracts import (
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
    grammar_for_keys,
)
from src.edit_regen.evaluation.generation import (
    GENERATION_METRICS_VERSION,
    DEPENDENCY_PAIRS,
    CollisionIndex,
    GenerationMetrics,
    ReferenceCalibration,
    parse_profile_text,
)


HASH_KEY = b"generation-schema-test-key"
KEYS = TEN_M_PROFILE_KEYS
GRAMMAR = grammar_for_keys(KEYS)
# A vocabulary of its own for mismatch tests; it shares field names, not identity.
SUBSET = ("region", "sex", "age")
# Two canonical rows. The second states an invalid Luhn digit, expiry month,
# CVV and IP address, and an obfuscated but structurally valid email.
ROWS = (
    {
        "region": "BR", "sex": "female", "given_name": "Ana", "email": "ana@example.com",
        "date_of_birth": "1990-04-12", "age": "35", "city": "Recife", "state": "Pernambuco",
        "postcode": "50000-000", "country": "Brazil", "national_id": "123.456.789-09",
        "credit_card_number": "4895370032792142", "card_expiry": "05/29", "cvv": "123",
        "phone_number": "+55 81 9999-0000", "ip_address": "10.0.0.1",
    },
    {
        "region": "BR", "sex": "male", "given_name": "Bruno", "email": "bruno(at)example[dot]com",
        "date_of_birth": "02/11/1985", "age": "40", "city": "Salvador", "state": "Bahia",
        "postcode": "40000-000", "country": "Brazil", "national_id": "987.654.321-00",
        "credit_card_number": "4895-3700-3279-2143", "card_expiry": "13/29", "cvv": "12a",
        "phone_number": "+55 71 8888-0000", "ip_address": "999.0.0.1",
    },
)  # fmt: skip


def _render(values, keys=KEYS):
    return grammar_for_keys(keys).render(tuple((key, values[key]) for key in keys if key in values))


def _parsed(text, keys=KEYS):
    return parse_profile_text(text, profile_keys=keys, eos_present=True, eos_terminal=True)


def _calibrated(rows=ROWS):
    reference = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=KEYS)
    for row in rows:
        reference.update(_parsed(_render(row)))
    return reference


def test_reference_and_generation_shards_round_trip_and_merge():
    profiles = [_parsed(_render(row)) for row in ROWS]
    reference = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=KEYS)
    reference_shards = []
    for profile in profiles:
        reference.update(profile)
        shard = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=KEYS)
        shard.update(profile)
        reference_shards.append(shard.to_state())
    merged_reference = ReferenceCalibration.merge_states(
        json.loads(json.dumps(reference_shards)), hash_key=HASH_KEY
    )
    assert merged_reference.to_state() == reference.to_state()
    assert merged_reference.finalize() == reference.finalize()
    assert merged_reference.identity_hash == reference.identity_hash

    generation = GenerationMetrics(hash_key=HASH_KEY, reference=reference, profile_keys=KEYS)
    generation_shards = []
    for profile in profiles:
        generation.update(profile)
        shard = GenerationMetrics(hash_key=HASH_KEY, reference=merged_reference, profile_keys=KEYS)
        shard.update(profile)
        generation_shards.append(shard.to_state())
    merged_generation = GenerationMetrics.merge_states(
        json.loads(json.dumps(generation_shards)), hash_key=HASH_KEY, reference=merged_reference
    )
    assert merged_generation.to_state() == generation.to_state()
    assert merged_generation.finalize() == generation.finalize()

    result = generation.finalize()
    assert (
        result["version"] == GENERATION_METRICS_VERSION
        and result["profile_keys"] == list(KEYS)
    )
    assert list(result["fields"]) == list(KEYS)
    assert result["validity"]["parse_valid"]["rate"] == 1.0
    assert result["validity"]["complete_schema"]["count"] == 0  # no address, tax_id, passport, driver_license
    assert result["schema"]["maximum_key_presence_absolute_difference"] == 0.0
    assert {name: result["fields"][name]["type"] for name in ("age", "sex", "region", "state", "country", "phone_number")} == {
        "age": "numeric", "sex": "categorical", "region": "categorical", "state": "categorical",
        "country": "categorical", "phone_number": "string",
    }  # fmt: skip
    fields = result["fields"]
    # Shape and arithmetic are separate: each of these states one well formed
    # value that the field's rule rejects, so the layout scores 1.0 and the
    # rule 0.5. A checksum failure is not a malformed value.
    for name, rule in (
        ("credit_card_number", "luhn"),  # second card fails Luhn
        ("card_expiry", "expiry_month"),  # month 13
        ("cvv", "cvv_digits"),  # a letter
        ("ip_address", "ip_address"),  # octet 999
    ):
        assert fields[name]["format_valid_rate"] == 1.0
        assert fields[name]["semantic_valid_rate"] == 0.5
        assert fields[name]["semantic_checked"] == 2
        assert fields[name]["semantic_rule"] == rule
    assert fields["email"]["format_valid_rate"] == 1.0  # (at)/[dot] spellings are corpus conventions
    assert fields["date_of_birth"]["format_valid_rate"] == 1.0  # two date spellings
    # A field with no semantic rule reports no semantic keys at all.
    assert "semantic_valid_rate" not in fields["given_name"]
    assert fields["age"]["range_valid_rate"] == 1.0 and fields["age"]["numeric_distribution"]["std_ratio"] == 1.0
    assert fields["national_id"]["string_distribution"]["shape_distance"]["total_variation"] == 0.0
    assert set(result["dependencies"]) == {f"{left}|{right}" for left, right in DEPENDENCY_PAIRS}
    assert "semantic_consistency" not in result


def test_dependencies_condition_on_decades_and_identifier_shapes():
    reference = _calibrated()
    generation = GenerationMetrics(hash_key=HASH_KEY, reference=reference, profile_keys=KEYS)
    # Same decades as the reference: age 30s with a 1990s birth, 40s with a 1980s birth.
    generation.update(_parsed(_render({**ROWS[0], "age": "31", "date_of_birth": "17 May 1999"})))
    generation.update(_parsed(_render({**ROWS[1], "age": "49", "date_of_birth": "1980/01/01"})))
    # A third profile whose phone keeps the reference shape but a novel value.
    generation.update(_parsed(_render({**ROWS[0], "phone_number": "+55 11 1234-5678"})))
    result = generation.finalize()["dependencies"]
    age_birth = result["age|date_of_birth"]
    assert age_birth["count"] == 3 and age_birth["coverage_rate"] == 1.0
    assert age_birth["normalized_mutual_information"] == pytest.approx(1.0)
    assert age_birth["reference"]["normalized_mutual_information"] == pytest.approx(1.0)
    assert age_birth["joint_distance"]["unseen_mass"] == 0.0  # 30s/1990s and 40s/1980s are both reference cells
    region_phone = result["region|phone_number"]
    assert region_phone["joint_distance"]["unseen_mass"] == 0.0  # shape, not identity
    assert region_phone["normalized_mutual_information"] == 0.0  # one region, one shape
    # An unparseable date lands in one explicit bucket rather than being dropped.
    broken = GenerationMetrics(hash_key=HASH_KEY, reference=reference, profile_keys=KEYS)
    broken.update(_parsed(_render({**ROWS[0], "date_of_birth": "someday"})))
    summary = broken.finalize()
    assert summary["dependencies"]["age|date_of_birth"]["count"] == 1
    assert summary["dependencies"]["age|date_of_birth"]["joint_distance"]["unseen_mass"] == 1.0
    # "someday" has no layout the calendar rule can read, so it is malformed
    # rather than semantically wrong, and it is excluded from the rule's base.
    assert summary["fields"]["date_of_birth"]["format_valid_rate"] == 0.0
    assert summary["fields"]["date_of_birth"]["range_valid_rate"] == 0.0
    assert summary["fields"]["date_of_birth"]["semantic_checked"] == 0
    assert summary["fields"]["date_of_birth"]["semantic_valid_rate"] == 0.0


def test_only_pairs_inside_the_vocabulary_are_evaluated():
    metrics = GenerationMetrics(hash_key=HASH_KEY, profile_keys=SUBSET, near_collision_threshold=1)
    assert metrics.finalize()["dependencies"] == {}
    metrics = GenerationMetrics(
        hash_key=HASH_KEY, profile_keys=("region", "state", "city"), near_collision_threshold=1
    )
    assert set(metrics.finalize()["dependencies"]) == {"region|state", "state|city"}


@pytest.mark.parametrize("aggregate", [ReferenceCalibration, GenerationMetrics])
def test_states_record_their_vocabulary_and_reject_missing_or_foreign_ones(aggregate):
    state = aggregate(hash_key=HASH_KEY, profile_keys=KEYS).to_state()
    assert state["profile_keys"] == list(KEYS)
    assert aggregate.merge_states([state], hash_key=HASH_KEY).profile_keys == KEYS
    anonymous = dict(state)
    anonymous.pop("profile_keys")
    with pytest.raises(ValueError, match="profile_keys"):
        aggregate.merge_states([anonymous], hash_key=HASH_KEY)
    for other_keys in (tuple(reversed(KEYS)), SUBSET):
        other = aggregate(hash_key=HASH_KEY, profile_keys=other_keys, **(
            {"near_collision_threshold": 1} if aggregate is GenerationMetrics else {}
        )).to_state()
        with pytest.raises(ValueError, match="profile_keys"):
            aggregate.merge_states([state, other], hash_key=HASH_KEY)


@pytest.mark.parametrize("aggregate", [ReferenceCalibration, GenerationMetrics])
def test_wrong_parsed_schema_is_rejected_before_updating_counts(aggregate):
    metrics = aggregate(hash_key=HASH_KEY, profile_keys=KEYS)
    before = metrics.to_state()
    with pytest.raises(ValueError, match="field vocabulary"):
        metrics.update(_parsed(_render({"region": "BR", "age": "32"}, SUBSET), SUBSET))
    assert metrics.to_state() == before


def test_generation_rejects_reference_with_different_schema():
    reference = ReferenceCalibration(hash_key=HASH_KEY, profile_keys=SUBSET)
    with pytest.raises(ValueError, match="field vocabulary"):
        GenerationMetrics(hash_key=HASH_KEY, reference=reference, profile_keys=KEYS)


def test_invalid_generations_are_counted_without_accepting_unknown_fields():
    generation = GenerationMetrics(hash_key=HASH_KEY, reference=_calibrated(), profile_keys=KEYS)
    unknown_key = GRAMMAR.render((("region", "DE"), ("first_name", "Ada")))
    misordered = GRAMMAR.render((("national_id", "X"), ("region", "DE")))
    for text in (_render(ROWS[0]), unknown_key, misordered):
        generation.update(_parsed(text))
    result = generation.finalize()
    assert result["profiles"] == 3
    assert result["validity"]["parse_valid"]["count"] == 1
    assert result["validity"]["allowed_keys"]["count"] == 2
    assert result["validity"]["ordered_keys"]["count"] == 1
    assert result["fields"]["region"]["presence"] == 3
    assert "first_name" not in result["fields"]
    # An unseen categorical value fails the reference range check, not the format check.
    assert result["fields"]["region"]["format_valid_rate"] == 1.0
    assert result["fields"]["region"]["range_valid_rate"] == pytest.approx(1 / 3)


def test_collision_index_uses_the_stated_vocabulary():
    keys = ("region", "email")
    index = CollisionIndex(hash_key=HASH_KEY, profile_keys=keys, near_collision_threshold=2)
    reference = ([10, 11, 20, 99], [PROFILE_TOKEN_ROLE_VALUE] * 3 + [0], [0, 0, 1, -1])
    index.add_reference(*reference, eos_token_id=99)
    hit = index.query(*reference, eos_token_id=99)
    assert hit.exact_full_profile and hit.near_collision
    assert hit.exact_field_matches == keys and hit.identifier_matches == ("email",)
    miss = index.query([10, 11, 21, 99], reference[1], reference[2], eos_token_id=99)
    assert not miss.exact_full_profile and not miss.near_collision
    assert miss.exact_field_matches == ("region",) and miss.identifier_matches == ()
    merged = CollisionIndex.merge_states([index.to_state(), index.to_state()], hash_key=HASH_KEY)
    assert merged.profile_keys == keys and merged.reference_profiles == 2
    assert merged.finalize()["fields"]["email"]["indexed_profiles"] == 2
    metrics = GenerationMetrics(hash_key=HASH_KEY, profile_keys=keys, near_collision_threshold=2)
    metrics.update(_parsed(_render({"region": "BR", "email": "a@b.co"}, keys), keys), collision=hit)
    collisions = metrics.finalize()["collisions"]
    assert collisions["evaluated"] == 1 and collisions["identifier_field_match_counts"] == {"email": 1}
    assert collisions["near_collision_rate"] == 1.0
