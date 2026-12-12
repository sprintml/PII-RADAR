"""Cache indexing, atomic publication and the build helpers (`data.cache_utils`)."""

import pyarrow as pa
import pytest

from src.edit_regen.data.cache_utils import (
    ArrowRows,
    DatasetIndex,
    atomic_cache_directory,
    run_ordered,
    source_identity,
    source_identity_problem,
    split_stream_writers,
)


def test_cache_index_applies_sample_cap_before_duplicates():
    index = DatasetIndex.create(10, num_samples=3, n_duplicates=2)
    assert len(index) == 6
    assert [index.resolve(item) for item in range(6)] == [0, 1, 2, 0, 1, 2]
    assert index.repeat([4, 5, 6, 7]) == (4, 5, 6, 4, 5, 6)
    with pytest.raises(IndexError):
        index.resolve(6)


def test_cache_index_even_stride_spreads_the_cap_over_the_whole_cache():
    index = DatasetIndex.create(10, num_samples=3, n_duplicates=None, even_stride=True)
    assert index.span == 10
    assert [index.resolve(item) for item in range(3)] == [0, 3, 6]
    assert index.repeat(list(range(10))) == (0, 3, 6)


def test_cache_index_even_stride_reaches_the_last_row():
    index = DatasetIndex.create(2477661, num_samples=300000, n_duplicates=None,
                                even_stride=True)
    rows = [index.resolve(item) for item in range(len(index))]
    assert len(set(rows)) == len(rows)
    assert rows[-1] > 2477661 - 10


def test_cache_index_even_stride_is_a_no_op_without_a_cap():
    index = DatasetIndex.create(10, num_samples=None, n_duplicates=2, even_stride=True)
    assert index.span == 10
    assert [index.resolve(item) for item in range(20)] == list(range(10)) * 2


def test_atomic_cache_directory_preserves_destination_on_failure(tmp_path):
    destination = tmp_path / "cache"
    destination.mkdir()
    (destination / "old").write_text("old", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        with atomic_cache_directory(destination, force=True) as temporary:
            (temporary / "new").write_text("new", encoding="utf-8")
            raise RuntimeError("boom")
    assert (destination / "old").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".cache.building-*"))


def test_split_stream_writers_write_one_readable_stream_per_split(tmp_path):
    schema = pa.schema([pa.field("value", pa.int64())])
    paths = {split: tmp_path / f"{split}.arrow" for split in ("train", "validation")}
    with split_stream_writers(paths, schema) as writers:
        writers["train"].write_batch(pa.RecordBatch.from_pylist([{"value": 1}, {"value": 2}],
                                                                schema=schema))
    assert [ArrowRows(paths["train"])[index] for index in range(2)] == [{"value": 1},
                                                                       {"value": 2}]
    assert len(ArrowRows(paths["validation"])) == 0


def test_run_ordered_in_process_initializes_once_and_keeps_chunk_order():
    initialized, consumed = [], []
    run_ordered(lambda chunk: chunk * 10, [3, 1, 2], consumed.extend, workers=1,
                initializer=initialized.append, initargs=("config",))
    assert initialized == ["config"]
    assert consumed == [30, 10, 20]


def test_source_identity_problem_names_the_first_difference(tmp_path):
    path = tmp_path / "shard.parquet"
    path.write_bytes(b"abc")
    stored = source_identity(path, include_hash=True)
    assert source_identity_problem(source_name="shard", source_path=path, stored=stored) is None
    path.write_bytes(b"abd")
    assert source_identity_problem(source_name="shard", source_path=path,
                                   stored=stored) == "shard content changed"
    path.write_bytes(b"abcd")
    assert source_identity_problem(source_name="shard", source_path=path,
                                   stored=stored) == "shard size changed"
    path.unlink()
    assert source_identity_problem(source_name="shard", source_path=path,
                                   stored=stored).startswith("shard cannot be read")
