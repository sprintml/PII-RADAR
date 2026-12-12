"""The shared data layer (`visualization.data`): live input caching and detection-rate parsing."""

import time

import pytest
import yaml

from tests.visualization.builders import pd  # noqa: F401  (skips the module without the plotting stack)
from src.edit_regen.visualization.data import DataError, LiveFiles, parse_detection_rates


def test_live_inputs_are_parsed_once_until_they_change(mia_inputs):
    files = LiveFiles(mia_inputs["root"])
    parses = []
    path = mia_inputs["source"] / "scrub_raw.csv"
    for _ in range(2):
        files.read("live/scrub_raw.csv", lambda raw: parses.append(len(raw)) or len(raw))
    assert len(parses) == 1
    before = files.watch_stamp()
    time.sleep(0.01)
    path.write_text(path.read_text() + "\n")
    assert files.watch_stamp() != before
    files.read("live/scrub_raw.csv", lambda raw: parses.append(len(raw)) or len(raw))
    assert len(parses) == 2


def test_detection_rates_must_be_keyed_by_corpus():
    with pytest.raises(DataError, match="keyed by corpus"):
        parse_detection_rates(yaml.safe_dump({"version": 1, "rates": {"elsewhere": {}}}).encode())
