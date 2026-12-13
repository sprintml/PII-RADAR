"""Joining the parts of a sharded `run_scrub` run."""

from __future__ import annotations

import json

import pytest
import typer

from src.detection_bench.commands.merge_scrub_shards import shard_paths


def write_shard(directory, split: str, scrubber: str, index: int, total: int, rows: list[dict]) -> None:
    path = directory / f"{split}.{scrubber}.{index}-of-{total}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_shards_come_back_in_index_order(tmp_path) -> None:
    """`run_scrub` shards contiguously, so index order is corpus order; `10` must not sort before `2`."""
    for index in range(12):
        write_shard(tmp_path, "mockaroo_world", "openpipe", index, 12, [{"i": index}])
    ordered = shard_paths(tmp_path, "mockaroo_world", "openpipe")
    assert [int(path.stem.split(".")[-1].split("-")[0]) for path in ordered] == list(range(12))


def test_a_missing_shard_is_refused(tmp_path) -> None:
    """Silently merging an incomplete set would drop a slice of the corpus."""
    for index in (0, 1, 3):
        write_shard(tmp_path, "mockaroo_world", "openpipe", index, 4, [{"i": index}])
    with pytest.raises(typer.BadParameter, match="missing"):
        shard_paths(tmp_path, "mockaroo_world", "openpipe")


def test_shards_disagreeing_on_the_total_are_refused(tmp_path) -> None:
    write_shard(tmp_path, "mockaroo_world", "openpipe", 0, 4, [{"i": 0}])
    write_shard(tmp_path, "mockaroo_world", "openpipe", 1, 8, [{"i": 1}])
    with pytest.raises(typer.BadParameter, match="shard count"):
        shard_paths(tmp_path, "mockaroo_world", "openpipe")


def test_another_scrubbers_shards_are_ignored(tmp_path) -> None:
    write_shard(tmp_path, "mockaroo_world", "openpipe", 0, 1, [{"i": 0}])
    write_shard(tmp_path, "mockaroo_world", "presidio", 0, 1, [{"i": 0}])
    (path,) = shard_paths(tmp_path, "mockaroo_world", "openpipe")
    assert "openpipe" in path.name


def test_no_shards_at_all_is_refused(tmp_path) -> None:
    with pytest.raises(typer.BadParameter, match="no mockaroo_world"):
        shard_paths(tmp_path, "mockaroo_world", "openpipe")
