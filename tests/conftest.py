"""Fixtures shared by the external evaluation-corpus tests."""

import pytest

from src.edit_regen.data import registry
from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA

# One 10M pool row in the shape `CachedPooledProfileDataset` returns it, so the
# external corpora can be conditioned without the pool cache being present.
# Every field id is stated, so it satisfies any record's required fields.
FIXTURE_PROFILE = {
    "source_index": 0,
    "source_id": "profiles:fixture-1",
    # Closed by EOS (id 2 in the test tokenizers), as the pool cache closes its rows.
    "input_ids": [7, 8, 2],
    "profile_token_roles": [1, 2, 1],
    "profile_field_ids": list(range(len(TEN_M_PROFILE_SCHEMA.keys))),
    "encoder_input_ids": [101, 17, 102],
    "encoder_attention_mask": [1, 1, 1],
}


class _FixtureProfileSplit:
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict:
        return dict(FIXTURE_PROFILE)


@pytest.fixture
def fixture_profile_pool(monkeypatch):
    """Draw every conditioning profile from one fixture pool row."""
    monkeypatch.setattr(
        registry, "instantiate_task", lambda *args, **kwargs: _FixtureProfileSplit()
    )
    return FIXTURE_PROFILE
