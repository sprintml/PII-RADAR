"""The shared evaluation storage primitive: the atomic JSON writer."""

import json

from src.edit_regen.evaluation.artifact_io import write_json


def test_write_json_promotes_the_document_and_leaves_no_partial(tmp_path):
    path = write_json(tmp_path / "nested" / "inventory.json", {"b": 1, "a": [2]})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": [2], "b": 1}
    assert not path.with_suffix(".json.partial").exists()
