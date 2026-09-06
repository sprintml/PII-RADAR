"""Small, verified, lazily cached slices for the single-visual feedback loop."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from .data import DEFAULT_CONFIG, DataError, load_config


class PaperData:
    """Reuse one instance in a notebook or watcher; no full Bundle is loaded.

    Only selected manifests/metric CSVs are read and hashed. Cached files are
    invalidated by size/mtime/ctime, and a changed bundle index clears the cache.
    This verifies the selected inputs, not the full report's scientific audit.
    """

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = (
            load_config(Path(config)) if not isinstance(config, dict) else config
        )
        self.root = Path(data_root or self.config["data_root"]).resolve()
        self._cache = {}
        self._watched = set()
        self._index_stamp = None
        self._index = {}
        self.used = {}
        self.csv_reads = 0

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def begin(self):
        """Start a visual's dependency record and refresh the index if needed."""
        self.used = {}
        path = self.root / "bundle.json"
        stamp = self._stamp(path)
        if stamp != self._index_stamp:
            index = json.loads(path.read_bytes())
            self._index = {
                item["path"]: item["sha256"]
                for item in index["files"] + index.get("derived_files", [])
            }
            self._cache.clear()
            self._index_stamp = stamp

    @property
    def epochs(self):
        return [stage["epoch"] for stage in self.config["vae"]["stages"]]

    @property
    def subsets(self):
        return self.config["subsets"]

    def _read(self, relative, *, csv=False):
        relative = str(relative)
        if relative not in self._index:
            raise DataError(f"Unindexed paper input: {relative}")
        path = self.root / relative
        self._watched.add(relative)
        stamp = self._stamp(path)
        cached = self._cache.get(relative)
        if cached is None or cached[0] != stamp:
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != self._index[relative]:
                raise DataError(
                    f"Snapshot integrity check failed: {path}; collect --refresh explicitly"
                )
            if self._stamp(path) != stamp:
                raise DataError(f"Input changed while reading: {path}; retry")
            if csv:
                value = pd.read_csv(io.BytesIO(payload), float_precision="round_trip")
                self.csv_reads += 1
            else:
                value = json.loads(payload)
            self._cache[relative] = stamp, value
        self.used[relative] = self._index[relative]
        return self._cache[relative][1]

    def table(self, name, epoch, subset):
        if name not in {"field_format", "field_diversity", "field_format_templates"}:
            raise DataError(f"Not a paper-mode metric table: {name}")
        if subset not in self.subsets:
            raise DataError(f"Unknown subset {subset!r}; choose from {self.subsets}")
        stages = [s for s in self.config["vae"]["stages"] if s["epoch"] == epoch]
        if not stages:
            raise DataError(
                f"Unknown cumulative epoch {epoch}; choose from {self.epochs}"
            )
        stage = stages[0]
        directory = Path("vae") / stage["directory"] / subset
        manifest = self._read(directory / "manifest.json")
        if not manifest["checkpoint_sha256"].startswith(stage["checkpoint_prefix"]):
            raise DataError(f"Wrong checkpoint: {directory}")
        frame = self._read(directory / "metrics" / f"{name}.csv", csv=True)
        keys = ["route", "field"] + (["template"] if name.endswith("templates") else [])
        if frame.duplicated(keys).any():
            raise DataError(f"Duplicate paper input identities: {directory}/{name}")
        # Callers cannot mutate the cached source frame through their result.
        return frame.copy()

    def changed(self):
        """Cheap watcher check; never scan/hash the full 109 MB snapshot."""
        try:
            if self._stamp(self.root / "bundle.json") != self._index_stamp:
                return True
            return any(
                self._stamp(self.root / path) != stamp
                for path, (stamp, _) in self._cache.items()
            )
        except OSError:
            return True

    def watch_stamp(self):
        """Include actual on-disk changes even after an unsuccessful read."""
        result = []
        for name in ["bundle.json", *sorted(self._watched)]:
            try:
                stamp = self._stamp(self.root / name)
            except OSError:
                stamp = None
            result.append((name, stamp))
        return tuple(result)
