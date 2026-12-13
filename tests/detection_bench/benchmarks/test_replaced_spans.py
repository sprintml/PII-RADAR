"""Replaced-span tables: one eval-identical pass per rewriter file, document context, PII-RADAR profiles, parquet cache."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.detection_bench.benchmarks import replaced_spans as rs
from src.detection_bench.benchmarks.radar import PLACEHOLDER, REGENERATED

TEXT = "Dear Mary Jones, mail mary@example.org or ann@example.org, call 555-123-4567 from 10.1.2.3 (nurse)."
SPANS = [
    ("PERSON_NAME", "Mary Jones"),
    ("EMAIL", "mary@example.org"),
    ("EMAIL", "ann@example.org"),
    ("PHONE", "555-123-4567"),
    ("IPV4", "10.1.2.3"),
]
PROFILE = (
    "region:DK; sex:female; given_name:Karen; last_name:Holm; email:karen.holm@mail.dk; date_of_birth:03/04/1971; "
    "phone_number:40 17 08 17; ip_address:3a5b:fa1c:795a::9b50:3b27:d7fb"
)
SCRUBBED = "Dear Karen Holm, mail karen.holm@mail.dk or ann@example.org, call 40 17 08 17 from 10.1.2.3 (nurse)."
LEDGER = [
    {"original": "Mary Jones", "replacement": "Karen Holm"},
    {"original": "mary@example.org", "replacement": "karen.holm@mail.dk"},
    {"original": "555-123-4567", "replacement": "40 17 08 17"},
]


def _record(scrubbed=SCRUBBED, sample_id="spy_medical:1", **extra):
    spans = []
    for label, value in SPANS:
        start = TEXT.index(value)
        spans.append({"start": start, "end": start + len(value), "label": label, "value": value})
    return {
        "sample_id": sample_id,
        "language": "en",
        "meta": {"region": None, "locale": "us"},
        "text": TEXT,
        "spans": spans,
        "ignore_spans": [],
        "scrubbed_text": scrubbed,
        **extra,
    }


def _write(tmp_path, records, scrubber="radar_lora_2x", name="documents"):
    path = tmp_path / "spy_medical" / f"{name}.{scrubber}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _radar_record(**extra):
    return _record(
        radar_replacements=json.dumps(LEDGER), radar_profiles=json.dumps([PROFILE]), **extra
    )


def test_parse_profile_splits_at_the_first_colon():
    profile = rs.parse_profile(PROFILE)
    assert profile["region"] == "DK" and profile["phone_number"] == "40 17 08 17"
    assert profile["ip_address"] == "3a5b:fa1c:795a::9b50:3b27:d7fb", "an IPv6 address keeps its colons"
    assert rs.parse_profile("email:a@b.org; email:c@d.org; broken")["email"] == "a@b.org"
    assert rs.profiles_of(json.dumps([PROFILE, "region:PL"])) == [profile, {"region": "PL"}]
    assert rs.profiles_of(None) == [] and rs.profiles_of("not json") == []
    assert rs.identity_regions(rs.profiles_of(json.dumps([PROFILE, "region:PL", "region:DK"]))) == ("DK", "PL")
    assert rs.split_identity("DK|PL") == ("DK", "PL") and rs.split_identity(None) == ()


def test_profiles_of_reads_one_profile_per_line_of_a_several_profile_prefix():
    prefix = "\n".join([PROFILE, "region:PL; given_name:Ola", "region:DK; given_name:Mads"])
    profiles = rs.profiles_of(json.dumps([prefix, "region:SE"]))
    assert [p["region"] for p in profiles] == ["DK", "PL", "DK", "SE"], "piece order, then line order"
    assert profiles[0] == rs.parse_profile(PROFILE), "the first line is the one-profile reading"
    assert profiles[1]["given_name"] == "Ola" and profiles[2]["given_name"] == "Mads"
    assert rs.identity_regions(profiles) == ("DK", "PL", "SE")


def test_collect_keeps_the_replaced_spans_with_their_context(tmp_path):
    replaced = rs.collect(_write(tmp_path, [_radar_record()]))
    spans = replaced.spans.set_index(rs.GOLD)
    assert list(replaced.spans.columns) == list(rs.SPAN_COLUMNS)
    assert set(spans.index) == {"Mary Jones", "mary@example.org", "555-123-4567"}, "kept spans are no replacements"
    assert spans.loc["555-123-4567", rs.SURROGATE] == "40 17 08 17"
    assert set(spans[rs.OUTCOME]) == {REGENERATED}
    row = spans.loc["mary@example.org"]
    assert (row[rs.BENCHMARK], row[rs.SCRUBBER], row[rs.SAMPLE_ID]) == ("spy_medical", "radar_lora_2x", "spy_medical:1")
    assert (row[rs.LANGUAGE], row[rs.LOCALE], row[rs.IDENTITY]) == ("en", "us", "DK")
    assert pd.isna(row[rs.REGION])
    profiles = replaced.profiles
    assert list(profiles[rs.SAMPLE_ID]) == ["spy_medical:1"] and json.loads(profiles[rs.PROFILES].item()) == [PROFILE]


def test_collect_keeps_placeholders_and_leaves_profiles_empty_without_the_column(tmp_path):
    scrubbed = SCRUBBED.replace("karen.holm@mail.dk", "anonymized_email_1@example.com")
    ledger = [{**pair, "replacement": "anonymized_email_1@example.com"} if pair["original"] == "mary@example.org" else pair
              for pair in LEDGER]
    record = _record(scrubbed=scrubbed, anonymizer_replacements=json.dumps(ledger))
    replaced = rs.collect(_write(tmp_path, [record], scrubber="anonymizer_4b"))
    outcomes = replaced.spans.set_index(rs.GOLD)[rs.OUTCOME]
    assert outcomes["mary@example.org"] == PLACEHOLDER
    assert replaced.profiles.empty and set(replaced.spans[rs.IDENTITY]) == {""}


def test_collect_refuses_a_masker(tmp_path):
    with pytest.raises(ValueError, match="not a rewriter"):
        rs.collect(_write(tmp_path, [_record()], scrubber="presidio_t07"))


def test_cache_round_trip_and_invalidation(tmp_path):
    path = _write(tmp_path, [_radar_record()])
    cache_dir = tmp_path / "cache"
    assert not rs.is_cached(path, cache_dir=cache_dir)
    loaded = rs.load_many([path], workers=1, cache_dir=cache_dir)
    assert rs.is_cached(path, cache_dir=cache_dir)
    spans_path, profiles_path = rs.cache_paths(path, cache_dir)
    assert spans_path.name == "spy_medical.radar_lora_2x.spans.parquet" and profiles_path.exists()
    fresh = rs.collect(path)
    pd.testing.assert_frame_equal(loaded.spans, fresh.spans.reindex(columns=list(rs.SPAN_COLUMNS)), check_dtype=False)
    _write(tmp_path, [_radar_record(), _radar_record(sample_id="spy_medical:2")])
    assert not rs.is_cached(path, cache_dir=cache_dir), "a rewritten source is stale"
    assert len(rs.load_many([path], workers=1, cache_dir=cache_dir).spans) == 2 * len(fresh.spans)


def test_gold_frame_carries_the_document_context(tmp_path):
    benchmarks_dir = tmp_path / "benchmarks"
    documents = benchmarks_dir / "spy_medical" / "documents.jsonl"
    documents.parent.mkdir(parents=True)
    documents.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    gold = rs.load_gold(["spy_medical"], benchmarks_dir=benchmarks_dir, cache_dir=tmp_path / "cache")
    assert list(gold.columns) == list(rs.GOLD_COLUMNS)
    assert sorted(gold[rs.VALUE]) == sorted(value for _, value in SPANS)
    assert set(gold[rs.LOCALE]) == {"us"} and set(gold[rs.SAMPLE_ID]) == {"spy_medical:1"}
    assert rs.gold_cache_path("spy_medical", tmp_path / "cache").exists()


def test_agreement_with_the_eval_counters(tmp_path):
    spans = rs.collect(_write(tmp_path, [_radar_record()])).spans
    counters = {
        f"{label}|{outcome}|{surrogate}": 1
        for label, outcome, surrogate in zip(spans[rs.LABEL], spans[rs.OUTCOME], spans[rs.SURROGATE], strict=True)
    }
    result = {"benchmark": "spy_medical", "scrubber": "radar_lora_2x", "span_eval": {"radar": {"surrogates": counters}}}
    assert rs.agreement(spans, [result]).empty
    counters["EMAIL|regenerated|someone@else.org"] = 2
    mismatch = rs.agreement(spans, [result])
    assert len(mismatch) == 1 and mismatch[rs.CACHE_SPANS].item() == 2 and mismatch[rs.TABLE_SPANS].item() == 0


def test_profiles_column_is_the_wrappers():
    # Read, not imported: the wrapper module loads torch.
    source = (Path(__file__).resolve().parents[3] / "src" / "detection_bench" / "pii_detect" / "radar.py").read_text(encoding="utf-8")
    assert f'PROFILES_COLUMN = "{rs.PROFILES_COLUMN}"' in source


def test_duplicate_sample_ids_keep_their_own_record_profiles(tmp_path):
    from src.detection_bench.benchmarks import radar_conditioning as rc

    first = _radar_record()
    second = _radar_record()
    second['scrubbed_text'] = second['scrubbed_text'].replace('karen.holm@mail.dk', 'other@example.net')
    second['radar_replacements'] = second['radar_replacements'].replace('karen.holm@mail.dk', 'other@example.net')
    second['radar_profiles'] = second['radar_profiles'].replace('karen.holm@mail.dk', 'other@example.net')
    replaced = rs.collect(_write(tmp_path, [first, second]))
    assert replaced.profiles[rs.SAMPLE_ID].nunique() == 1
    assert replaced.profiles[rs.RECORD_ID].tolist() == [0, 1]
    frame = rc.conditioning_frame(replaced.spans, replaced.profiles, kinds=('EMAIL',))
    assert frame[rc.OWN].tolist() == [rc.EXACT, rc.EXACT]
    assert frame[rc.EXPECTED].tolist() == ['karen.holm@mail.dk', 'other@example.net']
    with pytest.raises(ValueError, match='Duplicate profile'):
        rc.conditioning_frame(replaced.spans.drop(columns=rs.RECORD_ID),
                              replaced.profiles.drop(columns=rs.RECORD_ID), kinds=('EMAIL',))
