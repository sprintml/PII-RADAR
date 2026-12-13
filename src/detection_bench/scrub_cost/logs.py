"""Recover per-run scrub cost from the slurm logs in `outputs/logs/detection_bench/scrub/`.

Nothing in the pipeline recorded timings, but every job left them in its log: the sbatch header lines
(`host=… job=…`, `detector=… input=… output=…`), `nvidia-smi -L` for the GPU model, and the tqdm bar
`scrub[<cache_key>]: …  n/total [elapsed<remaining, rate]` written by `Dataset.map`. One run is closed by
the `wrote N rows to <path>` line, so a log holding several scrubs (the privacy_filter loops) parses into
several runs and a killed job still yields a partial one.

The elapsed time is the map loop only: model load, dataset generation and the JSON write sit outside the
bar, which is what we want for a per-sample cost but understates the job's allocation by a few minutes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from ..pii_detect.registry import names_where

GPU_DETECTORS = names_where(gpu=True)

STATUS_FINISHED = "finished"
STATUS_SKIPPED = "skipped"
STATUS_INCOMPLETE = "incomplete"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"
COSTED_STATUSES = frozenset({STATUS_FINISHED, STATUS_INCOMPLETE, STATUS_CANCELLED, STATUS_FAILED})

DEVICE_GPU = "gpu"
DEVICE_CPU = "cpu"

CANCEL_MARKERS = ("CANCELLED AT", "DUE TO TIME LIMIT", "PREEMPTION")
FAILURE_MARKERS = (
    "Traceback (most recent call last)",
    "No space left on device",
    "giving up after",
    "CUDA out of memory",
    "srun: error",
)

JOB_HEADER_PREFIX = "host="
RUN_HEADER_PREFIX = "detector="
GPU_NAME_RE = re.compile(r"^GPU \d+: (?P<name>.+?) \(UUID:")
# `<array>_<task>_<tag>.log`, with `_wNN` on the per-worker logs of the parallel privacy_filter runs.
LOG_NAME_RE = re.compile(r"^(?P<job>\d+)_(?P<task>\d+)_(?P<tag>.+?)(?:_w(?P<worker>\d+))?$")
BAR_RE = re.compile(
    r"""scrub\[(?P<key>[^\]]+)\]
        (?:\s+\(num_proc=(?P<num_proc>\d+)\))?:
        \s*(?P<pct>\d+)%\|[^|]*\|\s*(?P<done>\d+)/(?P<total>\d+)
        \s+\[(?P<elapsed>[0-9:]+)<""",
    re.VERBOSE,
)
# The privacy_filter loops announce each file instead of printing a `detector=` header per run.
START_RE = re.compile(r"^start: (?P<output>\S+)(?: \((?P<field>batch_size|workers)=(?P<value>\d+)\))?")
WROTE_RE = re.compile(r"^wrote (?P<rows>[\d,]+) rows to (?P<output>\S+)")
SKIP_RE = re.compile(r"^skip: (?P<output>\S+) already exists")


@dataclass(frozen=True)
class ScrubRun:
    """One `src.detection_bench.commands.run_scrub` invocation as reconstructed from a log."""

    log_path: str
    detector: str
    status: str
    output_path: str = ""
    input_path: str = ""
    cache_key: str = ""
    host: str = ""
    job_id: str = ""
    task_id: str = ""
    gpu_name: str = ""
    batch_size: int | None = None
    num_proc: int | None = None
    workers: int | None = None
    worker_index: int | None = None
    tag: str = ""
    n_done: int = 0
    n_total: int = 0
    elapsed_s: float = 0.0

    @property
    def device(self) -> str:
        """The per-worker logs never printed `nvidia-smi`, so the registry decides when they did not."""
        if self.gpu_name or self.detector in GPU_DETECTORS:
            return DEVICE_GPU
        return DEVICE_CPU

    @property
    def samples_per_s(self) -> float | None:
        return self.n_done / self.elapsed_s if self.elapsed_s and self.n_done else None

    @property
    def seconds_per_sample(self) -> float | None:
        return self.elapsed_s / self.n_done if self.n_done and self.elapsed_s else None

    @property
    def fraction_done(self) -> float | None:
        return self.n_done / self.n_total if self.n_total else None

    @property
    def projected_wall_s(self) -> float | None:
        """Wall time the run would have needed for all `n_total` rows at its observed rate."""
        seconds_per_sample = self.seconds_per_sample
        return seconds_per_sample * self.n_total if seconds_per_sample and self.n_total else None

    @property
    def gpu_hours(self) -> float:
        """Elapsed GPU-hours, counting one GPU per run — the workers of one job share a card."""
        return self.elapsed_s / 3600 if self.device == DEVICE_GPU else 0.0

    @property
    def cpu_hours(self) -> float:
        """Elapsed core-hours for CPU runs, using `--num-proc` as the core count when it is known."""
        if self.device != DEVICE_CPU:
            return 0.0
        return self.elapsed_s / 3600 * (self.num_proc or 1)


def parse_elapsed(text: str) -> float:
    """Seconds behind a tqdm `MM:SS` or `H:MM:SS` interval; hours are unbounded (`33:50:47`)."""
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


@dataclass
class _Bar:
    cache_key: str
    n_done: int
    n_total: int
    elapsed_s: float
    num_proc: int | None


def _detector_of(cache_key: str) -> str:
    """`scrub[piiranha:iiiorg/…:w256]` names the detector before the first colon."""
    return cache_key.split(":", 1)[0]


def _parse_kv_line(line: str) -> dict[str, str]:
    """`key=value` tokens of a header line; unknown extra fields (`mode=`, `files=`) are harmless."""
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def _int_or_none(fields: Mapping[str, str], key: str) -> int | None:
    value = fields.get(key, "")
    return int(value) if value.isdigit() else None


def _template_from_name(path: Path) -> ScrubRun:
    """Job, task and worker index carried by the log's file name, for logs whose header is missing."""
    template = ScrubRun(log_path=str(path), detector="", status=STATUS_INCOMPLETE)
    name = LOG_NAME_RE.match(path.stem)
    if name is None:
        return template
    return replace(
        template,
        job_id=name["job"],
        task_id=name["task"],
        tag=name["tag"],
        worker_index=int(name["worker"]) if name["worker"] else None,
    )


def parse_log(path: Path) -> list[ScrubRun]:
    """Every scrub run recorded in one log file, in the order they ran."""
    path = Path(path)
    template = _template_from_name(path)
    runs: list[ScrubRun] = []
    bar: _Bar | None = None
    failure = ""

    def close(*, output: str, status: str, rows: int | None = None) -> None:
        nonlocal bar, failure
        if bar is None and status != STATUS_SKIPPED:
            return
        run = replace(
            template,
            status=status,
            output_path=output or template.output_path,
            detector=template.detector or (_detector_of(bar.cache_key) if bar else ""),
            cache_key=bar.cache_key if bar else "",
            n_done=rows if rows is not None else (bar.n_done if bar else 0),
            n_total=bar.n_total if bar else 0,
            elapsed_s=bar.elapsed_s if bar else 0.0,
            num_proc=template.num_proc or (bar.num_proc if bar else None),
        )
        runs.append(run)
        bar, failure = None, ""

    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            # slurm appends its kill notice to whatever tqdm printed last, so markers are scanned
            # on every line rather than as a line kind of their own.
            if any(marker in line for marker in CANCEL_MARKERS):
                failure = STATUS_CANCELLED
            elif any(marker in line for marker in FAILURE_MARKERS):
                failure = failure or STATUS_FAILED
            if line.startswith(JOB_HEADER_PREFIX):
                fields = _parse_kv_line(line)
                template = replace(
                    template,
                    host=fields.get("host", ""),
                    job_id=fields.get("job", template.job_id),
                    task_id=fields.get("task", template.task_id),
                    workers=_int_or_none(fields, "workers"),
                )
                continue
            if line.startswith(RUN_HEADER_PREFIX):
                fields = _parse_kv_line(line)
                template = replace(
                    template,
                    detector=fields.get("detector", ""),
                    input_path=fields.get("input", ""),
                    output_path=fields.get("output", ""),
                    batch_size=_int_or_none(fields, "batch_size"),
                    num_proc=_int_or_none(fields, "num_proc"),
                )
                continue
            if start := START_RE.match(line):
                value = int(start["value"]) if start["value"] else None
                template = replace(
                    template,
                    output_path=start["output"],
                    batch_size=value if start["field"] == "batch_size" else template.batch_size,
                    workers=value if start["field"] == "workers" else template.workers,
                )
                continue
            if gpu_name := GPU_NAME_RE.match(line):
                template = replace(template, gpu_name=gpu_name["name"])
                continue
            if skip := SKIP_RE.match(line):
                close(output=skip["output"], status=STATUS_SKIPPED)
                continue
            if wrote := WROTE_RE.match(line):
                close(
                    output=wrote["output"],
                    status=STATUS_FINISHED,
                    rows=int(wrote["rows"].replace(",", "")),
                )
                continue
            if match := BAR_RE.search(line):
                bar = _Bar(
                    cache_key=match["key"],
                    n_done=int(match["done"]),
                    n_total=int(match["total"]),
                    elapsed_s=parse_elapsed(match["elapsed"]),
                    num_proc=int(match["num_proc"]) if match["num_proc"] else None,
                )

    if bar is not None:
        close(output=template.output_path, status=failure or STATUS_INCOMPLETE)
    return runs


def parse_logs(paths: Iterable[Path]) -> Iterator[ScrubRun]:
    """Runs from every log, skipping files that hold none (empty or died before the first batch)."""
    for path in paths:
        yield from parse_log(path)


def iter_log_paths(logs_dir: Path, pattern: str = "*.log") -> list[Path]:
    return sorted(Path(logs_dir).glob(pattern))
