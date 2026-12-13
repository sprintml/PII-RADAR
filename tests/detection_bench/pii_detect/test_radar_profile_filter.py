"""The restricted PII-RADAR profile sampler, over a fake in-memory pool (no export, no pool cache)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
import torch

from src.detection_bench.pii_detect.radar_profile_filter import (
    FilteredProfilePool,
    _row_values,
    is_english_plain_email,
    is_plain_email,
)


class FakePool:
    """Two files of rows `[index, EOS]`; row `i` states field ids `{0, i % 3}`."""

    def __init__(self, sizes: tuple[int, ...]) -> None:
        self.sizes = list(sizes)
        self.total = sum(sizes)
        starts = np.cumsum([0, *sizes[:-1]])
        self.columns = [
            (None, pa.array([[0, (start + i) % 3] for i in range(size)])) for start, size in zip(starts, sizes)
        ]

    def row(self, index: int) -> list[int]:
        return [index, -1]


@pytest.mark.parametrize("email", ["a.b@x.com", "ecreighton9d@bloomberg.com", " jo_1@mail.co.uk "])
def test_plain_email_accepts_literal_at_and_dot(email: str) -> None:
    assert is_plain_email(email)


@pytest.mark.parametrize(
    "email",
    ["a[at]x.com", "a (at) x [dot] com", "maria35(at)terra[dot]com[dot]br", "andradexx [at] bol.com.br", "a@x", ""],
)
def test_plain_email_rejects_obfuscations(email: str) -> None:
    assert not is_plain_email(email)


@pytest.mark.parametrize(
    ("region", "email", "expected"),
    [("US", "a@x.com", True), ("gb", "a@x.com", True), ("DE", "a@x.com", False), ("US", "a[at]x.com", False)],
)
def test_english_plain_email_rule(region: str, email: str, expected: bool) -> None:
    assert is_english_plain_email(region, email) is expected


def test_filtered_pool_draws_only_allowed_rows_deterministically() -> None:
    allowed = np.array([1, 4, 7])
    pool = FilteredProfilePool(FakePool((5, 5)), allowed)
    first = pool.sample(50, generator=torch.Generator().manual_seed(0))
    second = pool.sample(50, generator=torch.Generator().manual_seed(0))
    assert first == second
    assert {row[0] for row in first} <= set(allowed.tolist())
    assert len(pool) == 3


def test_filtered_pool_honours_required_fields() -> None:
    # Row i states fields {0, i % 3}: of the allowed rows 3, 5, 6 only row 5 states field 2.
    pool = FilteredProfilePool(FakePool((5, 5)), np.array([3, 5, 6]))
    rows = pool.sample(20, required={2}, generator=torch.Generator().manual_seed(1))
    assert {row[0] for row in rows} == {5}


def test_filtered_pool_rejects_out_of_range_rows() -> None:
    with pytest.raises(ValueError, match="outside the pool"):
        FilteredProfilePool(FakePool((2,)), np.array([2]))


def test_row_values_joins_one_fields_value_tokens_per_row() -> None:
    token_text = np.array(["region", ":", "U", "S", ";", ":D", "E", "x"], dtype=object)
    batch = pa.record_batch(
        {
            "input_ids": pa.array([[0, 1, 2, 3, 4, 7], [0, 5, 6, 4, 7]]),
            "profile_token_roles": pa.array([[1, 0, 2, 2, 0, 2], [1, 2, 2, 0, 2]], type=pa.list_(pa.uint8())),
            "profile_field_ids": pa.array([[0, -1, 0, 0, -1, 4], [0, 0, 0, -1, 4]], type=pa.list_(pa.int8())),
        }
    )
    assert _row_values(batch, 0, token_text) == ["US", "DE"]
    assert _row_values(batch.slice(1), 0, token_text) == ["DE"]
