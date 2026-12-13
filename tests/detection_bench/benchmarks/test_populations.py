"""Gold values and surrogates behind the benchmark recall, for the blind-MIA attacks."""

import json
import math

import pandas as pd

from src.detection_bench.benchmarks import populations
from src.detection_bench.benchmarks.eval import FULL, MISSED, PARTIAL
from src.detection_bench.benchmarks.radar import PLACEHOLDER, REGENERATED
from src.detection_bench.blind_mia.attack import TEXT_FIELD

TEXT = "Dear Mary Jones, mail mary@example.com or ann@example.org, call 555-123-4567 from 10.1.2.3 (nurse)."
SPANS = [
    ("PERSON_NAME", "Mary Jones"),
    ("EMAIL", "mary@example.com"),
    ("EMAIL", "ann@example.org"),
    ("PHONE", "555-123-4567"),
    ("IPV4", "10.1.2.3"),
    ("OCCUPATION", "nurse"),
]


def _record(scrubbed, sample_id="b:1"):
    spans = []
    for label, value in SPANS:
        start = TEXT.index(value)
        spans.append({"start": start, "end": start + len(value), "label": label, "value": value})
    return {"sample_id": sample_id, "text": TEXT, "spans": spans, "ignore_spans": [], "scrubbed_text": scrubbed}


def _write(tmp_path, records, scrubber="toy"):
    path = tmp_path / "spy_medical" / f"documents.{scrubber}.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_collect_keeps_every_label_with_its_primary_outcome(tmp_path):
    scrubbed = (
        TEXT.replace("Mary Jones", "[MASKED_PERSON]")
        .replace("mary@example.com", "[MASKED_EMAIL_ADDRESS]")
        .replace("4567", "[MASKED_PHONE_NUMBER]")  # `555-123` stays: six digits of the body, a partial leak
    )
    frame = populations.collect_span_populations(_write(tmp_path, [_record(scrubbed)]))
    assert list(frame.columns) == list(populations.COLUMNS)
    by_value = frame.set_index("value")
    assert by_value.loc["Mary Jones", "outcome"] == FULL and by_value.loc["Mary Jones", "field"] == "name"
    assert by_value.loc["mary@example.com", "outcome"] == FULL
    assert by_value.loc["ann@example.org", "outcome"] == MISSED
    assert by_value.loc["555-123-4567", "outcome"] == PARTIAL
    assert by_value.loc["10.1.2.3", "outcome"] == MISSED and by_value.loc["10.1.2.3", "field"] == "ip_address"
    assert by_value.loc["nurse", "outcome"] == MISSED, "kinds without a tuned attack field are kept"
    assert by_value.loc["nurse", "field"] == TEXT_FIELD
    assert frame.distance.isna().all(), "a masker yields no surrogate rows"
    assert set(frame.benchmark) == {"spy_medical"} and set(frame.scrubber) == {"toy"}


def test_rewriter_rows_carry_gold_outcomes_and_regenerated_surrogates(tmp_path):
    scrubbed = "Dear Alex Carter, mail anonymized_email_1@example.com or ann@example.org, call 555 123 4567 from 10.9.9.9 (nurse)."
    frame = populations.collect_span_populations(_write(tmp_path, [_record(scrubbed)], scrubber="anonymizer_4b"))
    gold = frame.loc[frame.distance.isna()].set_index("value")
    assert gold.loc["Mary Jones", "outcome"] == FULL and gold.loc["ann@example.org", "outcome"] == MISSED
    assert gold.loc["555-123-4567", "outcome"] == MISSED, "the digit pattern sees through regrouped separators"
    assert gold[populations.GOLD_COLUMN].isna().all(), "gold rows pair with nothing"
    surrogates = frame.loc[frame.distance.notna()].set_index("value")
    assert surrogates.loc["Alex Carter", "outcome"] == REGENERATED
    assert surrogates.loc["Alex Carter", populations.GOLD_COLUMN] == "Mary Jones", "a surrogate row is a pair"
    assert surrogates.loc["anonymized_email_1@example.com", populations.GOLD_COLUMN] == "mary@example.com"
    assert surrogates.loc["Alex Carter", "label"] == "PERSON_NAME" and surrogates.loc["Alex Carter", "distance"] > 0.5
    assert surrogates.loc["10.9.9.9", "outcome"] == REGENERATED and surrogates.loc["10.9.9.9", "field"] == "ip_address"
    assert surrogates.loc["anonymized_email_1@example.com", "outcome"] == PLACEHOLDER
    assert "ann@example.org" not in surrogates.index, "a kept value is no surrogate"


def test_extract_writes_parquet_once_and_load_tags_populations(tmp_path):
    scrubbed = TEXT.replace("Mary Jones", "[MASKED_PERSON]")
    path = _write(tmp_path, [_record(scrubbed)])
    out_dir = tmp_path / "pop"
    target = populations.extract_populations(path, out_dir=out_dir)
    assert target == out_dir / "spy_medical.toy.parquet" and target.exists()
    mtime = target.stat().st_mtime_ns
    assert populations.extract_populations(path, out_dir=out_dir).stat().st_mtime_ns == mtime, "reused"
    assert populations.has_pairs(target)
    loaded = populations.load_populations([target])
    assert set(loaded.population) == {populations.FALSE_NEGATIVE, populations.TRUE_POSITIVE}
    assert loaded.loc[loaded.value == "Mary Jones", "population"].item() == populations.TRUE_POSITIVE


def test_load_applies_the_distance_threshold_to_generated_rows_only(tmp_path):
    frame = pd.DataFrame(
        [
            ("b", "s", "1", "PERSON_NAME", "name", "Mary Jones", MISSED, math.nan, None),
            ("b", "s", "1", "PERSON_NAME", "name", "Mary Smith", REGENERATED, 0.5, "Mary Jones"),
            ("b", "s", "1", "PERSON_NAME", "name", "Alex Carter", REGENERATED, 0.9, "Ann Lee"),
            ("b", "s", "1", "PERSON_NAME", "name", "[NAME]", PLACEHOLDER, 1.0, "Ann Lee"),
        ],
        columns=list(populations.COLUMNS),
    )
    path = tmp_path / "b.s.parquet"
    frame.to_parquet(path, index=False)
    loaded = populations.load_populations([path])
    assert loaded.population.tolist() == [populations.FALSE_NEGATIVE, populations.GENERATED, populations.GENERATED]
    strict = populations.load_populations([path], radar_threshold=0.5)
    assert strict.value.tolist() == ["Mary Jones", "Alex Carter"], "the template fill at 0.5 drops, the leak stays"
    calls = []

    def resolver(benchmark: str, label: str) -> float:
        calls.append((benchmark, label))
        return 0.95

    calibrated = populations.load_populations([path], radar_threshold=resolver)
    assert calibrated.value.tolist() == ["Mary Jones"], "a per-cell threshold above both surrogates keeps the leak only"
    assert calls == [("b", "PERSON_NAME")], "resolved once per (benchmark, label), not per row"


def test_attack_values_are_distinct_and_disjoint():
    frame = pd.DataFrame(
        {
            "value": ["a@x.org", "a@x.org", "b@x.org", "c@x.org", "c@x.org", " ", "d@x.org", "e@x.org"],
            "population": ["fn", "fn", "fn", "fn", "tp", "tp", "tp", "gen"],
        }
    )
    assert populations.attack_values(frame, "fn", "tp").tolist() == ["a@x.org", "b@x.org"], "c is on both sides"
    assert populations.attack_values(frame, "tp", "fn").tolist() == ["d@x.org"], "blank values never count"
    assert populations.attack_values(frame, "fn", "gen").tolist() == ["a@x.org", "b@x.org", "c@x.org"]


def test_attack_occurrences_keep_repeats_and_both_sided_strings():
    frame = pd.DataFrame(
        {
            "population": ["fn", "fn", "fn", "tp", "tp", "tp"],
            "value": ["c@x.org", "a@x.org", "c@x.org", "c@x.org", " ", "d@x.org"],
        }
    )
    assert populations.attack_occurrences(frame, "fn").tolist() == ["c@x.org", "a@x.org", "c@x.org"]
    assert populations.attack_occurrences(frame, "tp").tolist() == ["c@x.org", "d@x.org"], "only blanks are dropped"


def test_load_tolerates_files_without_the_pair_column(tmp_path):
    legacy = pd.DataFrame(
        [("b", "s", "1", "PERSON_NAME", "name", "Alex Carter", REGENERATED, 0.9)],
        columns=[column for column in populations.COLUMNS if column != populations.GOLD_COLUMN],
    )
    path = tmp_path / "b.s.parquet"
    legacy.to_parquet(path, index=False)
    assert not populations.has_pairs(path)
    loaded = populations.load_populations([path])
    assert loaded[populations.GOLD_COLUMN].isna().all() and loaded.value.tolist() == ["Alex Carter"]
