"""The shared evaluation storage primitives: shard names and the Arrow shard writer."""

from pathlib import Path

import pyarrow as pa
import pytest

from src.edit_regen.evaluation.artifact_io import ShardWriter, shard_path, shard_suffix

SCHEMA = pa.schema([pa.field("row", pa.uint32(), nullable=False)])


def test_shard_names_stay_plain_for_an_unsharded_run():
    assert shard_suffix(0, 1) == ""
    assert shard_suffix(3, 12) == ".shard-03of12"
    path = Path("evaluation_outputs/run/metrics.json")
    assert shard_path(path, 0, 1) == path
    assert shard_path(path, 3, 12) == path.with_name("metrics.shard-03of12.json")


def test_a_closed_shard_writer_refuses_further_rows(tmp_path):
    writer = ShardWriter(tmp_path / "s.arrow", SCHEMA)
    writer.write({"row": [1]})
    writer.close()

    assert writer.closed
    with pytest.raises(RuntimeError, match="already finished"):
        writer.write({"row": [2]})
