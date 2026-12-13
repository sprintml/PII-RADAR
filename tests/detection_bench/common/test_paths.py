from pathlib import Path

from src.detection_bench.common.paths import split_scrubbed_stem


def test_split_scrubbed_stem_splits_on_the_last_dot():
    path = Path("/x/random_split/privasis_non_english.privacy_filter.json")
    assert split_scrubbed_stem(path) == ("privasis_non_english", "privacy_filter")
    assert split_scrubbed_stem(Path("openpii_english.presidio_t40.jsonl")) == ("openpii_english", "presidio_t40")
