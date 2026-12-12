"""Fixtures shared by the external evaluation-corpus tests."""

import json

import pytest

from src.edit_regen.data import external_pii
from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA

# One conditioning profile in the shape `_conditioning_profiles` renders them,
# so the external corpora can be conditioned without reading the pinned cohort
# or a tokenizer. Every field is stated, so it satisfies any record.
FIXTURE_PROFILE = {
    "source_id": "profiles:fixture-1",
    # Closed by EOS (id 2 in `regen_tokenizer`), as a rendered profile is.
    "input_ids": [7, 8, 2],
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


@pytest.fixture
def write_jsonl():
    """Write rows as one JSON object per line."""

    def write(path, rows):
        path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")

    return write


@pytest.fixture
def serve_hub_file(monkeypatch):
    """Make a dataset module's `hf_hub_download` return a local file instead."""

    def serve(module, path):
        monkeypatch.setattr(module, "hf_hub_download", lambda **_: str(path))

    return serve
