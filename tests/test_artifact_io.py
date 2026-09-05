"""Publication contracts for the shared evaluation storage primitives.

An evaluation publishes a bundle — several shards plus the manifest describing
them — and the only useful guarantee is all-or-nothing. Arrow makes a partial
write hard to notice: closing an IPC writer stamps a valid footer over whatever
was flushed, so a shard truncated by a dying worker parses cleanly and reads as
complete. These tests pin the behavior that makes that undetectable state
unreachable.
"""

import json
import os

import pyarrow as pa
import pytest

from src.edit_regen.evaluation.artifact_io import (
    BundleTransaction,
    ShardWriter,
    canonical_sha256,
    sha256_path,
    shard_row_count,
)


SCHEMA = pa.schema([pa.field("row", pa.uint32(), nullable=False)])
COMPLETION = "manifest-shard-000.json"


def _payload_names(directory):
    return sorted(child.name for child in directory.iterdir() if child.is_file())


def _staging_dirs(directory):
    return sorted(
        child.name for child in directory.iterdir()
        if child.is_dir() and child.name.startswith(".staging-")
    )


def _publish(directory, *, rows=(1, 2, 3), name="routes-shard-000.arrow"):
    with BundleTransaction(directory, staging_tag="rank000") as bundle:
        with bundle.shard_writer(name, SCHEMA) as writer:
            writer.write({"row": list(rows)})
        return bundle.commit({"shard_rank": 0}, completion_name=COMPLETION)


def test_a_committed_bundle_publishes_exactly_what_it_declares(tmp_path):
    directory = tmp_path / "decode"
    published = _publish(directory)

    assert published.name == COMPLETION
    assert _payload_names(directory) == [COMPLETION, "routes-shard-000.arrow"]
    assert _staging_dirs(directory) == []

    manifest = json.loads(published.read_text(encoding="utf-8"))
    descriptor = manifest["files"][0]
    shard = directory / descriptor["name"]
    assert descriptor["rows"] == shard_row_count(shard) == 3
    assert descriptor["bytes"] == shard.stat().st_size
    assert descriptor["sha256"] == sha256_path(shard)


@pytest.mark.parametrize("batches", [0, 1, 4])
def test_a_bundle_that_fails_mid_write_publishes_nothing(tmp_path, batches):
    """A truncated shard a later phase would read as complete is the whole risk."""
    directory = tmp_path / "decode"
    with pytest.raises(RuntimeError, match="worker died"):
        with BundleTransaction(directory, staging_tag="rank000") as bundle:
            writer = bundle.shard_writer("routes-shard-000.arrow", SCHEMA)
            for index in range(batches):
                writer.write({"row": [index]})
            raise RuntimeError("worker died")

    assert _payload_names(directory) == []
    assert _staging_dirs(directory) == []
    assert not list(directory.rglob("*.partial"))


def test_a_bundle_that_fails_after_its_shards_publishes_nothing(tmp_path):
    """Closing every writer is not publication; only commit is."""
    directory = tmp_path / "decode"
    with pytest.raises(RuntimeError, match="probe failed"):
        with BundleTransaction(directory, staging_tag="rank000") as bundle:
            with bundle.shard_writer("routes-shard-000.arrow", SCHEMA) as writer:
                writer.write({"row": [1, 2]})
            with bundle.shard_writer("posterior-shard-000.arrow", SCHEMA) as writer:
                writer.write({"row": [1, 2]})
            raise RuntimeError("probe failed")

    assert _payload_names(directory) == []


def test_leaving_a_bundle_without_committing_publishes_nothing(tmp_path):
    directory = tmp_path / "decode"
    with BundleTransaction(directory, staging_tag="rank000") as bundle:
        with bundle.shard_writer("routes-shard-000.arrow", SCHEMA) as writer:
            writer.write({"row": [1]})

    assert _payload_names(directory) == []
    assert _staging_dirs(directory) == []


def test_committing_twice_is_refused(tmp_path):
    directory = tmp_path / "decode"
    bundle = BundleTransaction(directory, staging_tag="rank000")
    with bundle.shard_writer("routes-shard-000.arrow", SCHEMA) as writer:
        writer.write({"row": [1]})
    bundle.commit({"shard_rank": 0}, completion_name=COMPLETION)

    with pytest.raises(RuntimeError, match="already committed"):
        bundle.commit({"shard_rank": 0}, completion_name=COMPLETION)


def test_committing_with_an_open_writer_is_refused(tmp_path):
    """An unclosed Arrow file has no footer, so its bytes are not yet an artifact."""
    directory = tmp_path / "decode"
    with BundleTransaction(directory, staging_tag="rank000") as bundle:
        bundle.shard_writer("routes-shard-000.arrow", SCHEMA)
        with pytest.raises(RuntimeError, match="still open"):
            bundle.commit({"shard_rank": 0}, completion_name=COMPLETION)

    assert _payload_names(directory) == []


def test_an_identical_retry_converges_instead_of_clobbering(tmp_path):
    """A rank that reruns after a crash must not have to hand-clean the directory."""
    directory = tmp_path / "decode"
    _publish(directory)
    first = sha256_path(directory / "routes-shard-000.arrow")

    _publish(directory)

    assert sha256_path(directory / "routes-shard-000.arrow") == first
    assert _payload_names(directory) == [COMPLETION, "routes-shard-000.arrow"]


def test_republishing_different_content_fails_closed(tmp_path):
    """Last-writer-wins would let a second attempt rewrite a published result."""
    directory = tmp_path / "decode"
    _publish(directory, rows=(1, 2, 3))
    original = sha256_path(directory / "routes-shard-000.arrow")

    with pytest.raises(FileExistsError, match="different content"):
        _publish(directory, rows=(9, 9, 9, 9))

    assert sha256_path(directory / "routes-shard-000.arrow") == original


def test_a_second_finalizer_cannot_truncate_the_first(tmp_path):
    """Two live transactions stage separately; publication decides the winner."""
    directory = tmp_path / "decode"
    first = BundleTransaction(directory, staging_tag="rank000")
    second = BundleTransaction(directory, staging_tag="rank000")
    assert first.staging_dir != second.staging_dir

    for bundle, rows in ((first, [1, 2, 3]), (second, [7])):
        with bundle.shard_writer("routes-shard-000.arrow", SCHEMA) as writer:
            writer.write({"row": rows})

    first.commit({"shard_rank": 0}, completion_name=COMPLETION)
    with pytest.raises(FileExistsError, match="different content"):
        second.commit({"shard_rank": 0}, completion_name=COMPLETION)

    assert shard_row_count(directory / "routes-shard-000.arrow") == 3
    assert _staging_dirs(directory) == [os.path.basename(second.staging_dir)]
    second.abort()
    assert _staging_dirs(directory) == []


def test_a_bundle_refuses_a_name_that_is_not_a_file_name(tmp_path):
    with BundleTransaction(tmp_path / "decode", staging_tag="rank000") as bundle:
        with pytest.raises(ValueError, match="bundle file name"):
            bundle.shard_writer("nested/routes.arrow", SCHEMA)
        with pytest.raises(ValueError, match="bundle file name"):
            bundle.shard_writer(".hidden.arrow", SCHEMA)


def test_a_bundle_refuses_to_write_one_name_twice(tmp_path):
    with BundleTransaction(tmp_path / "decode", staging_tag="rank000") as bundle:
        bundle.shard_writer("routes-shard-000.arrow", SCHEMA).close()
        with pytest.raises(ValueError, match="already part of this bundle"):
            bundle.shard_writer("routes-shard-000.arrow", SCHEMA)


def test_a_closed_shard_writer_refuses_further_rows(tmp_path):
    writer = ShardWriter(tmp_path / "s.arrow", SCHEMA)
    writer.write({"row": [1]})
    writer.close()

    assert writer.closed
    with pytest.raises(RuntimeError, match="already finished"):
        writer.write({"row": [2]})


def test_canonical_digests_ignore_key_order(tmp_path):
    """Identity must follow content, not the order a dict happened to be built."""
    assert canonical_sha256({"a": 1, "b": [2, 3]}) == canonical_sha256(
        {"b": [2, 3], "a": 1}
    )
    assert canonical_sha256({"a": 1}) != canonical_sha256({"a": 2})
