"""Record and span construction of the REDACT adapter, and the checksummed download, without the network."""

import hashlib
import io
import json

import pytest

from src.detection_bench.pii_quality.adapters import redact
from src.detection_bench.pii_quality.adapters.redact import (
    RedactAdapter,
    ReleaseFile,
    documents_from_records,
    fetch_release_file,
    official_keys,
)


def _entity(entity_type, string, start, end, **overrides):
    entity = {
        "entity_type": entity_type,
        "entity_string": string,
        "start": start,
        "end": end,
        "mention_index": 0,
        "disclosed": True,
        "disclosure_form": "complete",
        "sensitivity_tier": "MEDIUM",
    }
    return {**entity, **overrides}


FR_TEXT = "Nom: Marie Tremblay, courriel marie@x.ca"
RECORDS = [
    {
        "record_id": 7,
        "text": FR_TEXT,
        "mode": "coverage",
        "source": "covering_array",
        "target_entity_type": "Full_Name",
        "axes": {
            "domain": "HR",
            "format": "email",
            "difficulty": "easy",
            "length": "small",
            "density": "low",
            "code_switching": "none",
            "language": "FR_CA",
            "adjacency": "tight",
            "co_occurrence_pattern": "CO-001",
        },
        "entities": [
            _entity("Full_Name", "Marie Tremblay", 5, 19),
            _entity("First_Given_Name", "Marie", 5, 10),
            _entity("Personal_Email_Address", "marie@x.ca", 30, 40, disclosed=False, disclosure_form="partial"),
        ],
    },
    {
        "record_id": 7,  # the same upstream id with another text
        "text": "姓名：王小明",
        "axes": {"language": "ZH_TW", "domain": "finance", "format": "plain_text"},
        "entities": [
            _entity("Full_Name", "王小明", 3, 6),
            _entity("Org_Name", "never located", None, None, repair_status="string_not_in_text"),
        ],
    },
    {"record_id": 8, "text": "no axes at all", "entities": []},
]


def test_positional_ids_keep_duplicate_upstream_ids_apart():
    docs = list(documents_from_records(RECORDS))
    assert [doc.record_id for doc in docs] == ["0", "1", "2"]
    assert [doc.extra["record_id"] for doc in docs] == ["7", "7", "8"]
    assert all(doc.split == "full" and doc.dataset == "redact" for doc in docs)


def test_language_is_the_lowercased_upstream_code_and_script_comes_from_the_table():
    first, second, third = documents_from_records(RECORDS)
    assert (first.language, first.script, first.extra["language_code"]) == ("fr_ca", "Latn", "FR_CA")
    assert (second.language, second.script) == ("zh_tw", "Hant")
    assert third.language is None and third.script is None and third.extra["language_code"] == ""


def test_official_split_flag_needs_the_id_and_the_text_to_match():
    official = official_keys([RECORDS[0]])
    docs = list(documents_from_records(RECORDS, official))
    assert [doc.extra["official_split"] for doc in docs] == ["1", "0", "0"]


def test_axes_and_record_bookkeeping_become_string_meta_without_the_language():
    (first, *_) = documents_from_records(RECORDS)
    assert first.extra["domain"] == "HR" and first.extra["co_occurrence_pattern"] == "CO-001"
    assert first.extra["mode"] == "coverage" and first.extra["target_entity_type"] == "Full_Name"
    assert "language" not in first.extra, "language is the record's own field"


def test_spans_keep_offsets_and_disclosure_metadata_as_strings():
    first, second, _ = documents_from_records(RECORDS)
    full_name, given_name, email = first.spans
    assert (full_name.label, full_name.start, full_name.end) == ("Full_Name", 5, 19)
    assert FR_TEXT[full_name.start : full_name.end] == "Marie Tremblay" == full_name.value
    assert given_name.extra == {"disclosed": "true", "disclosure_form": "complete", "sensitivity_tier": "MEDIUM"}
    assert email.extra == {"disclosed": "false", "disclosure_form": "partial", "sensitivity_tier": "MEDIUM"}
    unlocated = second.spans[1]
    assert unlocated.start is None and unlocated.end is None and not unlocated.has_offsets
    assert unlocated.value == "never located"


def test_sharding_is_by_position():
    shard = list(documents_from_records(RECORDS, num_shards=2, shard_index=0))
    assert [doc.record_id for doc in shard] == ["0", "2"]


def test_fetch_release_file_skips_a_verified_copy_and_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    payload = b'[{"record_id": 1, "text": "x", "entities": []}]'
    digest = hashlib.sha256(payload).hexdigest()
    verified = ReleaseFile("present.json", len(payload), digest)
    (tmp_path / verified.filename).write_bytes(payload)
    monkeypatch.setattr(redact.urllib.request, "urlopen", lambda url: pytest.fail(f"unexpected download of {url}"))
    assert fetch_release_file(verified, tmp_path) == tmp_path / verified.filename

    monkeypatch.setattr(redact.urllib.request, "urlopen", lambda url: io.BytesIO(payload))
    tampered = ReleaseFile("tampered.json", len(payload), "0" * 64)
    with pytest.raises(ValueError):
        fetch_release_file(tampered, tmp_path)
    assert not list(tmp_path.glob("tampered.json*")), "a failed download leaves nothing behind"

    fresh = ReleaseFile("fresh.json", len(payload), digest)
    assert fetch_release_file(fresh, tmp_path).read_bytes() == payload


def test_adapter_reads_the_cached_files_and_flags_the_official_split(tmp_path, monkeypatch):
    (tmp_path / redact.FULL_FILE.filename).write_text(json.dumps(RECORDS), encoding="utf-8")
    (tmp_path / redact.OFFICIAL_SPLIT_FILE.filename).write_text(json.dumps([RECORDS[1]]), encoding="utf-8")
    monkeypatch.setattr(redact, "fetch_release_file", lambda release, cache_dir: cache_dir / release.filename)
    docs = list(RedactAdapter(cache_dir=tmp_path).iter_documents(limit=2))
    assert [doc.extra["official_split"] for doc in docs] == ["0", "1"]
    assert len(list(RedactAdapter(cache_dir=tmp_path, official_split_filename=None).iter_documents())) == 3


@pytest.mark.parametrize("kwargs", [{"filename": "nope.json"}, {"official_split_filename": "train.json"}])
def test_adapter_rejects_unknown_release_files(kwargs):
    with pytest.raises(ValueError):
        RedactAdapter(**kwargs)
