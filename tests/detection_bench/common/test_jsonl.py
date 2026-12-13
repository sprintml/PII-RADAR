import gzip
import json
from pathlib import Path

from src.detection_bench.common.jsonl import iter_deduplicated, read_jsonl, write_jsonl


def test_round_trip_skips_blank_lines_and_keeps_line_separators(tmp_path: Path):
    rows = [{"a": "x y"}, {"b": 2}]
    path = tmp_path / "rows.jsonl"
    assert write_jsonl(rows, path) == 2
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert list(read_jsonl(path)) == rows


def test_gzip_and_atomic_and_sort_keys(tmp_path: Path):
    path = tmp_path / "rows.jsonl.gz"
    write_jsonl([{"b": 1, "a": 2}], path, atomic=True, sort_keys=True)
    assert not list(tmp_path.glob("*.partial"))
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert handle.read() == '{"a": 2, "b": 1}\n'
    assert list(read_jsonl(path)) == [{"a": 2, "b": 1}]


def test_iter_deduplicated_keeps_first_record_per_template(tmp_path: Path):
    path = tmp_path / "x.jsonl"
    rows = [
        {"user_id": "u1", "template": "[NAME] wrote"},
        {"user_id": "u2", "template": "[NAME] wrote"},
        {"user_id": "u3", "template_ref": "t9", "template": "[NAME] wrote"},
        {"user_id": "u4"},
        {"user_id": "u5"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [r["user_id"] for r in iter_deduplicated(path)] == ["u1", "u3", "u4", "u5"]
    assert [r["user_id"] for r in iter_deduplicated(path, limit=2)] == ["u1", "u3"]
