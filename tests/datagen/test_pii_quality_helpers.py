"""The small shared helpers of `datagen.common` and `datagen.pii_quality`."""

import hashlib
import unicodedata

import pytest

from src.edit_regen.datagen.common.text import NON_ALNUM_RE, overlaps_any, strip_marks
from src.edit_regen.datagen.pii_quality import coherence
from src.edit_regen.datagen.pii_quality.adapters.base import get_adapter, in_shard
from src.edit_regen.datagen.pii_quality.email_pattern_sources import PatternTable, person_key
from src.edit_regen.datagen.pii_quality.regions import SOURCE_PHONE, SOURCE_REGION_COLUMN, region_failure_status
from src.edit_regen.datagen.pii_quality.verdict import Status


def test_in_shard_is_modulo_and_counts_every_row():
    rows = list("abcdefg")
    assert list(in_shard(rows, num_shards=3, shard_index=1)) == [(1, "b"), (4, "e")]
    assert list(in_shard(rows, num_shards=1, shard_index=0)) == list(enumerate(rows))
    assert list(in_shard(rows, num_shards=0, shard_index=5)) == list(enumerate(rows))
    shards = [dict(in_shard(rows, num_shards=3, shard_index=i)) for i in range(3)]
    assert sorted(i for shard in shards for i in shard) == list(range(len(rows)))


def test_overlaps_any_is_half_open():
    assert overlaps_any(2, 5, [(4, 9)])
    assert not overlaps_any(2, 5, [(5, 9), (0, 2)])
    assert not overlaps_any(2, 5, [])


def test_region_failure_status():
    assert region_failure_status(SOURCE_REGION_COLUMN) is Status.INVALID
    assert region_failure_status(None) is Status.INVALID
    assert region_failure_status(SOURCE_PHONE) is Status.SUSPECT


@pytest.mark.parametrize("text", ["Zoë Müller-Łukasz", "ÅNGSTRÖM_42", "東京 タワー", ""])
def test_coherence_fold_is_strip_marks_without_non_alphanumerics(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    assert coherence.fold(text) == NON_ALNUM_RE.sub("", without_marks) == NON_ALNUM_RE.sub("", strip_marks(text))


def test_person_key_is_the_blake2b_of_the_folded_pair():
    material = "adalovelace\0ada@x.org".encode()
    assert person_key("Ada Lovelace", "Ada@X.org") == int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")


def test_pattern_table_counts():
    table = PatternTable()
    table.merge({1: "PL|freemail|given.family\tPL|freemail|sep=dot|digits=none|extra=0\tPL"})
    table.merge({2: "PL|other|opaque\tPL|other|sep=none|digits=5+|extra=0\tPL", 1: "XX|other|opaque\tXX|other|d\tXX"})
    summary = table.as_dict()
    assert summary["shape"] == {"XX|other|opaque": 1, "PL|other|opaque": 1}
    assert summary["domain"] == {"XX|other": 1, "PL|other": 1}
    assert summary["totals"] == {"XX": 1, "PL": 1}


def test_get_adapter_rejects_unknown_names():
    with pytest.raises(KeyError):
        get_adapter("spy")
