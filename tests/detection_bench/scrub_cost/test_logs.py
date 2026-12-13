"""Recovering scrub cost from log text: the run header shapes, tqdm bars and the worker-shard fold."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.detection_bench.scrub_cost.logs import (
    DEVICE_CPU,
    DEVICE_GPU,
    STATUS_CANCELLED,
    STATUS_FINISHED,
    STATUS_SKIPPED,
    parse_elapsed,
    parse_log,
)
from src.detection_bench.scrub_cost.report import collapse_worker_shards, costed_runs, dedupe_runs, summarize

GPU_LOG = """host=sprint1 job=479553 task=5 gpu=0
detector=piiranha input=data/detection_bench/benchmarks/spy_medical/documents.jsonl output=data/detection_bench/scrubbed/spy_medical/documents.piiranha.jsonl batch_size=32
GPU 0: NVIDIA A40 (UUID: GPU-a56a3016-0ba9-2a4c-8395-7040c37f9725)
cuda True NVIDIA A40
scrub[piiranha:iiiorg/piiranha-v1-detect-personal-information:w256:s64]:   0%|          | 0/4491 [00:00<?, ? examples/s]\rscrub[piiranha:iiiorg/piiranha-v1-detect-personal-information:w256:s64]: 100%|##########| 4491/4491 [03:36<00:00, 20.77 examples/s]
wrote 4,491 rows to data/detection_bench/scrubbed/spy_medical/documents.piiranha.jsonl
finished data/detection_bench/scrubbed/spy_medical/documents.piiranha.jsonl
"""

CPU_LOG = """host=sprint2 job=479599 task=18
detector=presidio input=data/detection_bench/benchmarks/finer_test/documents.jsonl output=data/detection_bench/scrubbed/finer_test/documents.presidio.jsonl batch_size=16 num_proc=8 extra=
scrub[presidio] (num_proc=8): 100%|##########| 108378/108378 [06:20<00:00, 285.15 examples/s]
wrote 108,378 rows to data/detection_bench/scrubbed/finer_test/documents.presidio.jsonl
finished data/detection_bench/scrubbed/finer_test/documents.presidio.jsonl
"""

CANCELLED_LOG = """host=sprint4 job=467227 task=0 gpu=0 files=6
GPU 0: NVIDIA L40 (UUID: GPU-abdb3f00-3595-3729-0a69-66226c27a162)
start: data/detection_bench/scrubbed/external/openpii_english.privacy_filter.jsonl (batch_size=4)
scrub[privacy_filter:opf-viterbi:/models/opf]:   6%|#         | 1250/25000 [00:10:00<4:20:45,  2.08 examples/s]slurmstepd: error: *** JOB 467227 ON sprint4 CANCELLED AT 2026-08-23T22:17:57 ***
"""

MODE_HEADER_LOG = """host=sprint3 job=478327 task=2 gpu=0
detector=openpipe mode=replace input=data/detection_bench/corpora/privasis_english/documents.jsonl output=data/detection_bench/scrubbed/privasis_english/documents.openpipe_radar.jsonl batch_size=4
GPU 0: NVIDIA A40 (UUID: GPU-1)
scrub[openpipe_replace]: 100%|##########| 100/100 [00:50<00:00,  2.00s/ examples]
wrote 100 rows to data/detection_bench/scrubbed/privasis_english/documents.openpipe_radar.jsonl
"""

SKIP_LOG = """host=sprint1 job=1 task=0 gpu=0
detector=piiranha input=in.jsonl output=data/detection_bench/scrubbed/x/documents.piiranha.jsonl batch_size=32
skip: data/detection_bench/scrubbed/x/documents.piiranha.jsonl already exists
"""


def write_log(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "expected"),
    [("03:36", 216.0), ("00:00", 0.0), ("4:20:45", 15645.0), ("33:50:47", 121847.0)],
)
def test_parse_elapsed_reads_tqdm_intervals(text: str, expected: float) -> None:
    assert parse_elapsed(text) == expected


def test_gpu_run_takes_timing_from_the_last_bar(tmp_path: Path) -> None:
    (run,) = parse_log(write_log(tmp_path, "479553_5_benchmarks_piiranha.log", GPU_LOG))

    assert (run.detector, run.status, run.device) == ("piiranha", STATUS_FINISHED, DEVICE_GPU)
    assert run.gpu_name == "NVIDIA A40"
    assert (run.n_done, run.n_total, run.elapsed_s) == (4491, 4491, 216.0)
    assert run.samples_per_s == pytest.approx(20.79, abs=0.01)
    assert run.gpu_hours == pytest.approx(0.06, abs=0.001)
    assert run.job_id == "479553" and run.batch_size == 32


def test_cpu_run_counts_core_hours_from_num_proc(tmp_path: Path) -> None:
    (run,) = parse_log(write_log(tmp_path, "479595_18_benchmarks_cpu.log", CPU_LOG))

    assert (run.detector, run.device, run.num_proc) == ("presidio", DEVICE_CPU, 8)
    assert run.gpu_hours == 0.0
    assert run.cpu_hours == pytest.approx(8 * 380 / 3600, abs=1e-6)
    assert run.samples_per_s == pytest.approx(285.2, abs=0.1)


def test_killed_run_is_cancelled_and_projects_its_full_cost(tmp_path: Path) -> None:
    (run,) = parse_log(write_log(tmp_path, "467226_0_pf_split.log", CANCELLED_LOG))

    assert run.status == STATUS_CANCELLED
    # The kill notice rides on the same line as the bar; both have to be read off it.
    assert (run.n_done, run.n_total) == (1250, 25000)
    assert run.output_path.endswith("openpii_english.privacy_filter.jsonl")
    assert run.fraction_done == pytest.approx(0.05)
    assert run.projected_wall_s == pytest.approx(600 * 20)
    # privacy_filter is a GPU detector even though this log never printed nvidia-smi.
    assert run.device == DEVICE_GPU


def test_header_with_extra_fields_still_names_the_detector(tmp_path: Path) -> None:
    """`detector=openpipe mode=replace input=…` must not read as the detector `openpipe_replace`."""
    (run,) = parse_log(write_log(tmp_path, "478327_2_openpipe_radar.log", MODE_HEADER_LOG))

    assert run.detector == "openpipe"
    assert run.cache_key == "openpipe_replace"
    assert run.seconds_per_sample == pytest.approx(0.5)


def test_skipped_output_costs_nothing(tmp_path: Path) -> None:
    runs = parse_log(write_log(tmp_path, "1_0_gpu.log", SKIP_LOG))

    assert [run.status for run in runs] == [STATUS_SKIPPED]
    assert costed_runs(runs) == []


def test_worker_shards_of_one_job_fold_into_one_gpu_run(tmp_path: Path) -> None:
    shard = """scrub[privacy_filter:opf-viterbi:/models/opf]: 100%|#####| 4167/4167 [01:00<00:00,  69.45 examples/s]
wrote 4,167 rows to data/detection_bench/scrubbed/filled/x.privacy_filter.jsonl.shards/part-{index}.jsonl
"""
    logs = [
        write_log(tmp_path, f"467365_0_x.privacy_filter_w0{index}.log", shard.format(index=index))
        for index in range(2)
    ]
    # The second worker was the slow one, so the GPU was busy for its 90 s, not for 60 + 90.
    logs[1].write_text(logs[1].read_text().replace("[01:00<", "[01:30<"), encoding="utf-8")
    runs = [run for log in logs for run in parse_log(log)]

    assert [run.worker_index for run in runs] == [0, 1]
    (folded,) = collapse_worker_shards(runs)
    assert (folded.n_done, folded.workers, folded.elapsed_s) == (8334, 2, 90.0)
    assert folded.gpu_hours == pytest.approx(90 / 3600)


def test_dedupe_prefers_the_finished_attempt(tmp_path: Path) -> None:
    partial = CANCELLED_LOG.replace(
        "start: data/detection_bench/scrubbed/external/openpii_english.privacy_filter.jsonl (batch_size=4)",
        "start: data/detection_bench/scrubbed/spy_medical/documents.piiranha.jsonl (batch_size=4)",
    ).replace("privacy_filter:opf-viterbi:/models/opf", "piiranha:iiiorg/piiranha-v1-detect-personal-information")
    runs = parse_log(write_log(tmp_path, "1_0_a.log", partial)) + parse_log(
        write_log(tmp_path, "479553_5_b.log", GPU_LOG)
    )

    (kept,) = dedupe_runs(runs)
    assert kept.status == STATUS_FINISHED


def test_summary_groups_by_detector_and_can_split_on_the_model(tmp_path: Path) -> None:
    runs = parse_log(write_log(tmp_path, "479553_5_a.log", GPU_LOG)) + parse_log(
        write_log(tmp_path, "479595_18_b.log", CPU_LOG)
    )
    old_privacy_filter = parse_log(write_log(tmp_path, "1_0_c.log", CANCELLED_LOG))
    new_privacy_filter = parse_log(
        write_log(tmp_path, "2_0_d.log", CANCELLED_LOG.replace("opf-viterbi:/models/opf", "openai/privacy-filter"))
    )

    rows = summarize(runs)
    assert [(row["detector"], row["device"], row["n_runs"]) for row in rows] == [
        ("piiranha", DEVICE_GPU, 1),
        ("presidio", DEVICE_CPU, 1),
    ]
    assert rows[0]["gpu_h"] == pytest.approx(0.06, abs=0.001)
    assert rows[1]["cpu_core_h"] == pytest.approx(0.84, abs=0.01)

    split = summarize(old_privacy_filter + new_privacy_filter, by_cache_key=True)
    assert len(split) == 2 and {row["detector"] for row in split} == {"privacy_filter"}
