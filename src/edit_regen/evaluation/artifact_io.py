"""Storage primitives shared by the evaluation artifact packages.

Every evaluation that persists artifacts writes them the same way: Arrow IPC
shards streamed through :class:`ShardWriter`, plus JSON and CSV documents. All
three stage a ``*.partial`` file and promote it with :func:`os.replace`, so no
reader ever observes a half-written file.

Per-file atomicity is not enough on its own. One evaluation publishes a *bundle*
— several shards plus the manifest that describes them — and promoting each file
as it happens to finish means a job that dies midway leaves a directory of
individually valid files that together describe nothing that ever ran. Arrow
makes this worse than it sounds: closing an IPC writer stamps a valid footer
over however many batches were flushed, so a truncated shard is
indistinguishable from a complete one. :class:`BundleTransaction` owns the whole
bundle instead: every file is written into a private staging directory and
nothing becomes visible until :meth:`BundleTransaction.commit` has hashed each
one and published them together, completion record last.

Publication is no-clobber. A file that already exists is never overwritten; an
identical one converges (so a retried worker is idempotent) and a differing one
fails closed naming the path.

Durability is best-effort: files and their containing directories are
``fsync``-ed where the platform allows, and where it does not, only atomic
visibility is guaranteed — not survival of a power loss.

Format-specific contracts — schemas, directory names, manifest keys — belong to
each evaluation's own ``artifacts`` module, not here.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

_HASH_CHUNK_BYTES = 1024 * 1024

# Errors that mean "this filesystem cannot hard-link", not "this link is wrong".
_LINK_UNSUPPORTED = frozenset(
    {errno.EPERM, errno.EXDEV, errno.EMLINK, errno.ENOSYS, errno.EOPNOTSUPP}
)


def sha256_path(path: Path) -> str:
    """Digest one file in chunks.

    ``models.checkpoints`` and ``data.cache_utils`` each carry an identical
    helper. Storage primitives deliberately depend on nothing heavier than
    pyarrow, so importing either of those here — and with them torch and
    transformers — would be the wrong trade for five lines.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    with Path(path).open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry, where the platform supports it."""
    try:
        descriptor = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Documented in the module docstring: visibility stays atomic, but
        # durability across a power loss is not guaranteed here.
        pass
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class ArtifactDescriptor:
    """Identity of one published file, recorded in the completion record."""

    name: str
    rows: int
    bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "bytes": self.bytes,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactDescriptor":
        try:
            return cls(
                name=str(payload["name"]),
                rows=int(payload["rows"]),
                bytes=int(payload["bytes"]),
                sha256=str(payload["sha256"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"malformed file descriptor {payload!r}") from error


def shard_suffix(shard_index: int, shard_count: int) -> str:
    """Name one shard's artifacts; an unsharded run keeps its plain names."""
    if int(shard_count) <= 1:
        return ""
    return f".shard-{int(shard_index):02d}of{int(shard_count):02d}"


def shard_path(path: Path, shard_index: int, shard_count: int) -> Path:
    suffix = shard_suffix(shard_index, shard_count)
    return path if not suffix else path.with_name(
        f"{path.stem}{suffix}{path.suffix}"
    )


class ShardWriter:
    """Stream record batches into one Arrow IPC file."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.path = Path(path)
        self.schema = schema
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = self.path.with_suffix(self.path.suffix + ".partial")
        self._handle = self._temporary.open("wb")
        self._writer = ipc.new_file(self._handle, schema)
        self.rows = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def write(self, columns: Mapping[str, Sequence[Any]]) -> None:
        if self._closed:
            raise RuntimeError(f"{self.path.name} was already finished")
        missing = [name for name in self.schema.names if name not in columns]
        if missing:
            raise KeyError(f"artifact batch is missing {missing}")
        batch = pa.record_batch(
            [pa.array(columns[name], type=field.type) for name, field in
             zip(self.schema.names, self.schema, strict=True)],
            schema=self.schema,
        )
        self._writer.write_batch(batch)
        self.rows += batch.num_rows

    def close(self) -> None:
        if self._closed:
            return
        self._writer.close()
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        # Promote atomically so a killed worker never leaves a half shard that
        # a reader would mistake for a complete one. Inside a bundle
        # transaction this promotes only within the private staging directory.
        os.replace(self._temporary, self.path)

    def discard(self) -> None:
        """Close without promoting, leaving no artifact behind."""
        if self._closed:
            return
        self._writer.close()
        self._handle.close()
        self._closed = True
        self._temporary.unlink(missing_ok=True)

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exception: Any) -> None:
        if exception[0] is None:
            self.close()
        else:
            self.discard()


class BundleTransaction:
    """Publish a whole artifact bundle, or publish nothing at all.

    Files are staged in a private sibling directory and become visible only
    through :meth:`commit`, which hashes every payload file, records the
    inventory into the completion document, and publishes that document last.
    :meth:`abort` leaves no final path. Callers commit explicitly — an exception
    or an early exit aborts.
    """

    def __init__(self, directory: Path, *, staging_tag: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._staging = self.directory / (
            f".staging-{staging_tag}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self._staging.mkdir(parents=False, exist_ok=False)
        self._writers: dict[str, ShardWriter] = {}
        self._state = "open"

    @property
    def staging_dir(self) -> Path:
        return self._staging

    @property
    def committed(self) -> bool:
        return self._state == "committed"

    def _require_open(self) -> None:
        if self._state != "open":
            raise RuntimeError(f"this bundle was already {self._state}")

    @staticmethod
    def _require_bare_name(name: str) -> str:
        if not name or name != Path(name).name or name.startswith("."):
            raise ValueError(f"{name!r} is not a bundle file name")
        return name

    def shard_writer(self, name: str, schema: pa.Schema) -> ShardWriter:
        """Open one staged Arrow shard of this bundle."""
        self._require_open()
        self._require_bare_name(name)
        if name in self._writers:
            raise ValueError(f"{name!r} is already part of this bundle")
        writer = ShardWriter(self._staging / name, schema)
        self._writers[name] = writer
        return writer

    def descriptors(self) -> list[ArtifactDescriptor]:
        """Describe every staged payload file, in stable name order."""
        described = []
        for name in sorted(self._writers):
            writer = self._writers[name]
            staged = self._staging / name
            _fsync_file(staged)
            described.append(
                ArtifactDescriptor(
                    name=name,
                    rows=writer.rows,
                    bytes=staged.stat().st_size,
                    sha256=sha256_path(staged),
                )
            )
        return described

    def commit(
        self, completion: Mapping[str, Any], *, completion_name: str
    ) -> Path:
        """Publish every staged file, then the completion record."""
        self._require_open()
        self._require_bare_name(completion_name)
        unfinished = sorted(
            name for name, writer in self._writers.items() if not writer.closed
        )
        if unfinished:
            raise RuntimeError(
                f"cannot commit while {unfinished} are still open; close every "
                "shard writer first"
            )
        descriptors = self.descriptors()
        payload = dict(completion)
        payload["files"] = [descriptor.as_dict() for descriptor in descriptors]
        staged_completion = write_json(self._staging / completion_name, payload)
        _fsync_file(staged_completion)
        _fsync_directory(self._staging)

        for descriptor in descriptors:
            self._publish(descriptor.name)
        published = self._publish(completion_name)
        _fsync_directory(self.directory)

        self._state = "committed"
        shutil.rmtree(self._staging, ignore_errors=True)
        return published

    def abort(self) -> None:
        """Discard everything staged, leaving no final path."""
        if self._state == "committed":
            return
        for writer in self._writers.values():
            writer.discard()
        shutil.rmtree(self._staging, ignore_errors=True)
        self._state = "aborted"

    def _publish(self, name: str) -> Path:
        staged = self._staging / name
        final = self.directory / name
        try:
            os.link(staged, final)
        except FileExistsError:
            self._require_identical(staged, final)
        except OSError as error:
            if error.errno not in _LINK_UNSUPPORTED:
                raise
            self._copy_exclusive(staged, final)
        staged.unlink(missing_ok=True)
        return final

    def _require_identical(self, staged: Path, final: Path) -> None:
        """Converge on a byte-identical retry; fail closed on anything else."""
        if sha256_path(final) != sha256_path(staged):
            raise FileExistsError(
                f"{final} already exists with different content. A previous "
                "attempt published it; remove that bundle or decode into a "
                "fresh directory rather than overwriting it."
            )

    def _copy_exclusive(self, staged: Path, final: Path) -> None:
        """Publish without hard links, still refusing to clobber."""
        try:
            descriptor = os.open(str(final), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            self._require_identical(staged, final)
            return
        try:
            with os.fdopen(descriptor, "wb") as destination:
                with staged.open("rb") as source:
                    shutil.copyfileobj(source, destination)
                destination.flush()
                os.fsync(destination.fileno())
        except BaseException:
            final.unlink(missing_ok=True)
            raise

    def __enter__(self) -> "BundleTransaction":
        return self

    def __exit__(self, *exception: Any) -> None:
        # Publication is always explicit; anything else unwinds.
        if self._state == "open":
            self.abort()


def read_shard_batches(directory: Path, pattern: str) -> Iterator[pa.RecordBatch]:
    """Yield every record batch of the matching shards, in shard order."""
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matching {pattern!r} under {directory}")
    for path in paths:
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                yield reader.get_batch(index)


def shard_row_count(path: Path) -> int:
    """Count the rows an Arrow IPC file actually holds."""
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        return sum(
            reader.get_batch(index).num_rows
            for index in range(reader.num_record_batches)
        )


def git_commit() -> str | None:
    """Return the current commit, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=_REPOSITORY_ROOT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def canonical_json(payload: Any) -> str:
    """Serialize one payload so equal content always yields equal bytes."""
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    )


def canonical_sha256(payload: Any) -> str:
    """Digest a structure by its canonical serialization."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write one JSON document atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)
    return path


def write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> Path:
    """Write one CSV with a stable column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def copy_document(source: Path, destination: Path) -> Path:
    """Copy one small document into place atomically."""
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)
    return destination


__all__ = [
    "ArtifactDescriptor",
    "BundleTransaction",
    "ShardWriter",
    "canonical_json",
    "canonical_sha256",
    "copy_document",
    "git_commit",
    "read_shard_batches",
    "sha256_path",
    "shard_row_count",
    "write_csv",
    "write_json",
]
