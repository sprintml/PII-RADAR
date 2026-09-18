"""Fixtures shared by the external evaluation-corpus tests."""

import pytest

from src.edit_regen.data import external_pii
from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA

# One conditioning profile in the shape `_conditioning_profiles` renders them,
# so the external corpora can be conditioned without reading the pinned cohort
# or a tokenizer. Every field is stated, so it satisfies any record.
FIXTURE_PROFILE = {
    "source_id": "profiles:fixture-1",
    # Closed by EOS (id 2 in the test tokenizers), as a rendered profile is.
    "input_ids": [7, 8, 2],
    "encoder_input_ids": [101, 17, 102],
    "encoder_attention_mask": [1, 1, 1],
    "stated": frozenset(range(len(TEN_M_PROFILE_SCHEMA.keys))),
}


@pytest.fixture
def fixture_conditioning_profile(monkeypatch):
    """Condition every record on one already-rendered profile."""
    monkeypatch.setattr(
        external_pii.ExternalPIIEvalDataset,
        "_conditioning_profiles",
        lambda self: [dict(FIXTURE_PROFILE)],
    )
    return FIXTURE_PROFILE
