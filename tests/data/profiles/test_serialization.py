"""Rendering a profile to text: schema vocabulary, grammars, field spans and their parsing."""

import pytest

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_SERIALIZATION,
    PROFILE_SERIALIZATION_COMPACT,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
    ProfileSchema,
    grammar_for_keys,
    profile_grammar,
)
from src.edit_regen.data.profiles.serialization import annotate_offsets, render_profile
from tests.data.profiles.pool_rows import pool_row


@pytest.mark.parametrize("name,keys,message", [
    ("too-wide", tuple(f"f{index}" for index in range(128)), "int8"),
    ("dupes", ("email", "email"), "duplicate"),
], ids=["vocabulary_too_wide_for_int8_field_ids", "duplicate_keys"])
def test_schema_rejects_an_unrepresentable_vocabulary(name, keys, message):
    with pytest.raises(ValueError, match=message):
        ProfileSchema(name, keys)


def test_render_profile_emits_key_value_pairs_in_schema_order():
    values = {"email": "a@b.c", "region": "BR", "sex": "female"}
    text, spans = render_profile(values, TEN_M_PROFILE_KEYS)
    # Schema order, not mapping order: region(0) precedes sex(1) precedes email(4).
    # The 10M schema renders the compact grammar: no space after the colon.
    assert text == "region:BR; sex:female; email:a@b.c"
    assert [(role, field_id) for _, _, role, field_id in spans] == [
        (PROFILE_TOKEN_ROLE_KEY, 0),
        (PROFILE_TOKEN_ROLE_VALUE, 0),
        (PROFILE_TOKEN_ROLE_KEY, 1),
        (PROFILE_TOKEN_ROLE_VALUE, 1),
        (PROFILE_TOKEN_ROLE_KEY, 4),
        (PROFILE_TOKEN_ROLE_VALUE, 4),
    ]
    for start, stop, role, field_id in spans:
        key = TEN_M_PROFILE_KEYS[field_id]
        assert text[start:stop] == (key if role == PROFILE_TOKEN_ROLE_KEY else values[key])


def test_render_profile_skips_absent_and_empty_fields():
    text, _ = render_profile(
        {"region": "BR", "state": None, "postcode": "", "sex": "male"}, TEN_M_PROFILE_KEYS)
    assert text == "region:BR; sex:male"


def test_render_profile_refuses_a_row_with_no_field_to_state():
    with pytest.raises(ValueError, match="no non-empty allowed fields"):
        render_profile({"profile_id": "x", "source": "ours"}, TEN_M_PROFILE_KEYS)


def test_render_profile_never_serializes_profile_id_or_source():
    text, _ = render_profile(pool_row(7), TEN_M_PROFILE_KEYS)
    assert "row_00007" not in text
    assert "source" not in text


def test_each_schema_renders_its_own_grammar():
    """The pool dropped the space after the colon; Privasis keeps it."""
    compact = profile_grammar(PROFILE_SERIALIZATION_COMPACT)
    spaced = profile_grammar(PROFILE_SERIALIZATION)
    assert (compact.pair, compact.field) == (":", "; ")
    # The field separator keeps its space: `"; "` appears in no pool value,
    # while a bare `";"` does, so it is what stays unambiguous to split on.
    assert (spaced.pair, spaced.field) == (": ", "; ")
    assert grammar_for_keys(TEN_M_PROFILE_KEYS) is compact
    assert grammar_for_keys(PROFILE_KEYS) is spaced
    # An ad-hoc vocabulary is not a registered schema and keeps the original.
    assert grammar_for_keys(("email", "age")) is spaced

    values = {"region": "BR", "sex": "female"}
    pool_text, _ = render_profile(values, TEN_M_PROFILE_KEYS)
    assert pool_text == "region:BR; sex:female"
    privasis_text, _ = render_profile({"age": "32", "sex": "female"}, PROFILE_KEYS)
    assert privasis_text == "age: 32; sex: female"
    # An explicit grammar overrides the vocabulary's default.
    override, _ = render_profile(values, TEN_M_PROFILE_KEYS, grammar=spaced)
    assert override == "region: BR; sex: female"


def test_render_refuses_a_value_holding_the_field_separator():
    """A value containing "; " would render text that cannot be split back into
    the fields it came from, so it is refused rather than silently cached.
    """
    with pytest.raises(ValueError, match="field separator"):
        render_profile({"city": "Bonn; Bad Godesberg"}, TEN_M_PROFILE_KEYS)


def test_a_colon_inside_a_value_is_fine_because_a_segment_splits_at_its_first_one():
    text, spans = render_profile(
        {"region": "DE", "phone_number": "+49:30:1234567"}, TEN_M_PROFILE_KEYS)
    assert text == "region:DE; phone_number:+49:30:1234567"
    start, stop, role, _ = spans[-1]
    assert text[start:stop] == "+49:30:1234567"
    assert role == PROFILE_TOKEN_ROLE_VALUE


def test_annotate_offsets_rejects_a_token_spanning_two_fields():
    text, spans = render_profile({"region": "BR", "sex": "male"}, TEN_M_PROFILE_KEYS)
    # One "token" deliberately covering the whole string touches both fields.
    with pytest.raises(ValueError, match="spanning multiple profile fields"):
        annotate_offsets([(0, len(text))], spans, source_index="row_0")
