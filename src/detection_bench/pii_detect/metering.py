"""Per-batch wall / CPU / GPU telemetry around any scrubber, written as one CSV row per run.

The GPU numbers come from NVML for the whole card, so a co-tenant job on the same GPU inflates them;
only open a session for a run that holds the card. Wall time covers the scrub calls alone — model load
and I/O sit outside, which is what makes the per-sample figures comparable between detectors.
"""

from __future__ import annotations

import csv
import resource
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .base import BaseScrubber

METRICS_CSV_COLUMNS = (
    "timestamp",
    "detector",
    "device",
    "num_samples",
    "n_batches",
    "total_wall_s",
    "total_cpu_s",
    "per_sample_min_s",
    "per_sample_avg_s",
    "per_sample_max_s",
    "throughput_samples_per_s",
    "gpu_util_avg_pct",
    "gpu_util_max_pct",
    "gpu_mem_max_mb",
    "cpu_max_rss_kb",
)


@contextmanager
def nvml_session(device_index: int = 0) -> Iterator[object | None]:
    """An NVML device handle for the visible GPU, or None when NVML or the GPU is unavailable."""
    try:
        import pynvml
    except ImportError:
        yield None
        return
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        yield None
        return
    try:
        try:
            yield pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except pynvml.NVMLError:
            yield None
    finally:
        pynvml.nvmlShutdown()


def _gpu_sample(handle: object | None) -> tuple[float | None, float | None]:
    """`(utilization %, memory used MB)` for the handle, or Nones when it cannot be read."""
    if handle is None:
        return None, None
    import pynvml

    try:
        utilization = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        memory = float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / (1024 * 1024)
    except pynvml.NVMLError:
        return None, None
    return utilization, memory


@dataclass
class BatchTiming:
    n_samples: int
    wall_s: float
    cpu_s: float
    gpu_util_pct: float | None
    gpu_mem_mb: float | None


@dataclass
class MeteredScrubber(BaseScrubber):
    """Wraps a scrubber, recording wall and CPU time per batch and sampling GPU state after each."""

    inner: BaseScrubber
    nvml_handle: object | None = None
    timings: list[BatchTiming] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def cache_key(self) -> str:
        return self.inner.cache_key

    def scrub_batch(self, texts: Sequence[str]) -> list[str]:
        return self.scrub_batch_detailed(texts)[0]

    def scrub_batch_detailed(self, texts: Sequence[str]) -> tuple[list[str], Mapping[str, list[object]]]:
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        scrubbed, side_columns = self.inner.scrub_batch_detailed(texts)
        wall = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
        utilization, memory = _gpu_sample(self.nvml_handle)
        self.timings.append(BatchTiming(len(texts), wall, cpu, utilization, memory))
        return scrubbed, side_columns

    def metrics_row(self, *, device: str | None) -> dict[str, object]:
        """One `METRICS_CSV_COLUMNS` row summarizing every batch seen so far."""
        n_samples = sum(t.n_samples for t in self.timings)
        total_wall = sum(t.wall_s for t in self.timings)
        per_sample = [t.wall_s / t.n_samples for t in self.timings if t.n_samples]
        utilizations = [t.gpu_util_pct for t in self.timings if t.gpu_util_pct is not None]
        memories = [t.gpu_mem_mb for t in self.timings if t.gpu_mem_mb is not None]
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "detector": self.name,
            "device": device or "",
            "num_samples": n_samples,
            "n_batches": len(self.timings),
            "total_wall_s": round(total_wall, 4),
            "total_cpu_s": round(sum(t.cpu_s for t in self.timings), 4),
            "per_sample_min_s": round(min(per_sample), 6) if per_sample else "",
            "per_sample_avg_s": round(total_wall / n_samples, 6) if n_samples else "",
            "per_sample_max_s": round(max(per_sample), 6) if per_sample else "",
            "throughput_samples_per_s": round(n_samples / total_wall, 4) if total_wall else "",
            "gpu_util_avg_pct": round(sum(utilizations) / len(utilizations), 2) if utilizations else "",
            "gpu_util_max_pct": max(utilizations) if utilizations else "",
            "gpu_mem_max_mb": round(max(memories), 1) if memories else "",
            "cpu_max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }


def append_metrics_row(path: Path, row: Mapping[str, object]) -> None:
    """Append one row, writing the header when the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in METRICS_CSV_COLUMNS})
