"""Run a registered PII scrubber over a corpus JSON/JSONL file, adding ``scrubbed_text`` plus any side columns the
scrubber reports (``anonymizer_*``; ``openpipe_replacements`` under ``--openpipe-mode replace``; ``radar_replacements``
for radar); CPU scrubbers may use ``--num-proc``, and the anonymizers run under vLLM so they need
``.venv-vllm/bin/python`` instead. ``--mode`` picks a detector's rendering (radar: ``radar`` / ``redact``),
``--model`` a local export directory for the detectors that load one and ``--checkpoint`` one checkpoint of an
export that ships several (PII-RADAR revision ``radar_ckpts``). ``--radar-profile-pool`` points PII-RADAR at another profile
pool cache, e.g. the 27-field pool the ``benchmaxx`` exports were trained against.

    python -m src.detection_bench.commands.run_scrub --input data/detection_bench/corpora/openpii_english/documents.jsonl \\
        --detector privacy_filter --device cuda:0 --batch-size 32 \\
        --output data/detection_bench/scrubbed/openpii_english/documents.privacy_filter.jsonl
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer
from datasets import Dataset, load_dataset

from src.detection_bench.pii_detect.base import coerce_texts
from src.detection_bench.pii_detect.metering import MeteredScrubber, append_metrics_row, nvml_session
from src.detection_bench.pii_detect.registry import (
    SPECS,
    get_detector,
    get_spec,
    list_detectors,
    names_where,
)
from src.detection_bench.pii_detect.radar_profile_filter import PROFILE_FILTERS
from src.detection_bench.pii_detect.radar_quantization import QUANTIZATIONS

app = typer.Typer(add_completion=False)

DEFAULT_TEXT_COLUMN = "text"
SCRUBBED_COLUMN = "scrubbed_text"
ID_COLUMNS = ("sample_id", "user_id", "id", "doc_idx", "corpus_row_idx")
GPU_DETECTORS = names_where(gpu=True)
THRESHOLD_DETECTORS = names_where(score_threshold=True)
MODEL_DIR_DETECTORS = names_where(model_dir=True)
PROFILE_FILTER_DETECTORS = names_where(profile_filter=True)
PROFILE_POOL_DETECTORS = names_where(profile_pool=True)
CHECKPOINT_DETECTORS = names_where(checkpoint=True)
QUANTIZATION_DETECTORS = names_where(quantization=True)
PACKED_DETECTORS = names_where(packed=True)
MODE_DETECTORS = frozenset(name for name, spec in SPECS.items() if spec.modes)
MODES_BY_DETECTOR = {name: spec.modes for name, spec in SPECS.items() if spec.modes}


def _pin_cuda_device(device: str | None) -> str | None:
    """Map ``cuda[:N]`` onto the GPUs this process can already see.

    A caller-set ``CUDA_VISIBLE_DEVICES`` is kept and logical ``cuda:0`` used; overwriting it with the
    ``--device`` index would hide the allocated GPU or steal another job's.
    """
    if device is None or device == "cpu" or not device.startswith("cuda"):
        return device
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing is not None and existing != "":
        return "cuda"
    index = device.split(":", 1)[1] if ":" in device else "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = index
    return "cuda"


def _on_cuda(device: str | None) -> bool:
    return device is not None and str(device).startswith("cuda")


def _nvml_device_index() -> int:
    """NVML index of the GPU this process was given: slurm's cgroup leaves exactly one visible as 0."""
    first_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    return int(first_visible) if first_visible.isdigit() else 0


def _require_cuda_if_requested(detector: str, device: str | None) -> None:
    """Fail before model load when a GPU detector cannot see CUDA."""
    if not get_spec(detector).gpu:
        return
    if device is None or device == "cpu" or not str(device).startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    raise RuntimeError(
        f"CUDA requested for {detector} but no GPU is visible (CUDA_VISIBLE_DEVICES={visible!r})"
    )


def _load_records(input_path: Path) -> Dataset:
    """Load a JSON array or JSONL file as a Hugging Face dataset."""
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    if not cache_dir:
        cache_dir = str(
            Path(os.environ.get("TMPDIR", "/tmp")) / f"hf_datasets_{os.getpid()}"
        )
    return load_dataset(
        "json", data_files=str(input_path), split="train", cache_dir=cache_dir
    )


def _output_columns(
    dataset: Dataset,
    text_column: str,
    keep_all: bool,
    keep_columns: list[str],
    added_columns: Sequence[str] = (),
) -> list[str]:
    """Choose which columns to write, always including text, scrubbed_text and scrubber side columns."""
    if keep_all:
        return list(dataset.column_names)
    if keep_columns:
        cols = [c for c in keep_columns if c in dataset.column_names]
    else:
        cols = [c for c in ID_COLUMNS if c in dataset.column_names]
    for required in (text_column, SCRUBBED_COLUMN, *added_columns):
        if required in dataset.column_names and required not in cols:
            cols.append(required)
    return cols


@app.command()
def main(
    input_path: Path = typer.Option(
        ..., "--input", help="JSON array or JSONL with a text column."
    ),
    detector: str = typer.Option(..., help=f"One of: {', '.join(list_detectors())}."),
    output: Path = typer.Option(
        ..., "--output", help="Destination .jsonl or .parquet."
    ),
    text_column: str = typer.Option(DEFAULT_TEXT_COLUMN, help="Column to scrub."),
    device: str | None = typer.Option(
        None, help="cpu or cuda[:N]. Default: cuda if available."
    ),
    batch_size: int = typer.Option(
        32, help="Texts per scrub_batch / Dataset.map batch."
    ),
    num_proc: int | None = typer.Option(
        None, help="CPU Dataset.map workers. Ignored for GPU detectors."
    ),
    num_shards: int = typer.Option(1, help="Split the dataset across processes."),
    shard_index: int = typer.Option(0, help="This process's shard in [0, num_shards)."),
    limit: int | None = typer.Option(
        None, help="Optional prefix of rows (applied before sharding)."
    ),
    score_threshold: float | None = typer.Option(
        None,
        "--score-threshold",
        help=f"Minimum span confidence to mask, in [0, 1]. Only {', '.join(sorted(THRESHOLD_DETECTORS))}.",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        "--openpipe-mode",
        help=(
            "How the detector renders found PII; the first listed mode is the default. "
            + "; ".join(f"{name}: {', '.join(modes)}" for name, modes in sorted(MODES_BY_DETECTOR.items()))
            + ". openpipe 'tag' keeps this repo's [MASKED_*] masking, 'redact' / 'replace' return the library's "
            "own rewritten text (<PII:type/> tags, Faker surrogates); privasis_cleaner 'remove' deletes PII, "
            "'replace' asks for fictitious same-type values; radar 'radar' keeps the editor's rewrite of the gated "
            "spans, 'redact' masks them as [MASKED_PII] (gate-only detection export, no ledger)."
        ),
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help=(
            "Local model / export directory for detectors that load one; only "
            f"{', '.join(sorted(MODEL_DIR_DETECTORS))}. radar: hub/PII-RADAR (the radar default) or hub/PII-RADAR-detection "
            "(the redact default), RADAR_MODEL_DIR being the env fallback."
        ),
    ),
    radar_profile_filter: str | None = typer.Option(
        None,
        "--radar-profile-filter",
        help=(
            f"Sample PII-RADAR's surrogate profiles only from a named subset of its pool: {', '.join(PROFILE_FILTERS)}. "
            f"Only {', '.join(sorted(PROFILE_FILTER_DETECTORS))}."
        ),
    ),
    radar_profile_pool: Path | None = typer.Option(
        None,
        "--radar-profile-pool",
        help=(
            "Sample PII-RADAR's surrogate profiles from this pool cache instead of the export's profile_pool_path; it must "
            "render exactly the export's profile_fields (benchmaxx: the 27-field pool cache). "
            f"Only {', '.join(sorted(PROFILE_POOL_DETECTORS))}."
        ),
    ),
    radar_seed: int | None = typer.Option(
        None,
        "--radar-seed",
        help=(
            "Seed of PII-RADAR's profile draws. Give every part of a sharded run its own seed: with one seed all parts "
            f"draw the same profiles in the same order. Only {', '.join(sorted(PROFILE_POOL_DETECTORS))}."
        ),
    ),
    checkpoint: str | None = typer.Option(
        None,
        "--checkpoint",
        help=(
            "For an export that ships several checkpoints of one run (PII-RADAR revision radar_ckpts): which one to load, "
            f"e.g. checkpoint-7029; default the export's last. Only {', '.join(sorted(CHECKPOINT_DETECTORS))}."
        ),
    ),
    radar_quantization: str | None = typer.Option(
        None,
        "--radar-quantization",
        help=(
            f"Quantize the PII-RADAR export's frozen decoder on load, one of {', '.join(QUANTIZATIONS)}: int8 halves its "
            "weights (3 gate flips per 10k tokens against bf16), nf4 quarters them (30 per 10k); for GPUs the bf16 "
            f"Qwen3-4B export (7.8 GiB) does not fit. Only {', '.join(sorted(QUANTIZATION_DETECTORS))}."
        ),
    ),
    radar_packed: bool = typer.Option(
        False,
        "--radar-packed",
        help=(
            "Run each PII-RADAR batch as one row of real tokens with no padding (FlexAttention, PyTorch >= 2.5): about "
            f"1.4x faster on an A40, a few gate scores move. Only {', '.join(sorted(PACKED_DETECTORS))}."
        ),
    ),
    in_memory: bool = typer.Option(
        False,
        "--in-memory",
        help=(
            "Keep the scrubbed dataset in RAM instead of writing a cache-*.arrow file next to the input's arrow "
            "cache; for many runs over one HF_DATASETS_CACHE, where those files would pile up on disk."
        ),
    ),
    locale: str = typer.Option(
        "en_US", "--locale", help="Faker locale for openpipe --mode replace."
    ),
    keep_all: bool = typer.Option(
        False, "--keep-all", help="Write every input column plus scrubbed_text."
    ),
    keep_columns: list[str] = typer.Option(
        [], "--keep-column", help="Extra columns to keep (repeatable)."
    ),
    metrics_csv: Path | None = typer.Option(
        None,
        "--metrics-csv",
        help="Append one row of wall/CPU/GPU telemetry for this run to this CSV.",
    ),
) -> None:
    """Scrub ``text_column`` and write ``scrubbed_text`` next to the original text."""
    if detector not in list_detectors():
        raise typer.BadParameter(
            f"unknown detector {detector!r}; choose from {list_detectors()}"
        )
    if not input_path.exists():
        raise typer.BadParameter(f"input not found: {input_path}")
    if num_shards < 1:
        raise typer.BadParameter("num_shards must be >= 1")
    if not 0 <= shard_index < num_shards:
        raise typer.BadParameter(f"shard_index must be in [0, {num_shards})")
    if score_threshold is not None:
        if detector not in THRESHOLD_DETECTORS:
            raise typer.BadParameter(
                f"--score-threshold is only supported by {sorted(THRESHOLD_DETECTORS)}, not {detector!r}"
            )
        if not 0.0 <= score_threshold <= 1.0:
            raise typer.BadParameter(
                f"--score-threshold must be in [0, 1], got {score_threshold}"
            )
    if model is not None and detector not in MODEL_DIR_DETECTORS:
        raise typer.BadParameter(
            f"--model is only supported by {sorted(MODEL_DIR_DETECTORS)}, not {detector!r}"
        )
    if radar_profile_filter is not None:
        if detector not in PROFILE_FILTER_DETECTORS:
            raise typer.BadParameter(
                f"--radar-profile-filter is only supported by {sorted(PROFILE_FILTER_DETECTORS)}, not {detector!r}"
            )
        if radar_profile_filter not in PROFILE_FILTERS:
            raise typer.BadParameter(
                f"--radar-profile-filter must be one of {PROFILE_FILTERS}, got {radar_profile_filter!r}"
            )
    if radar_profile_pool is not None:
        if detector not in PROFILE_POOL_DETECTORS:
            raise typer.BadParameter(
                f"--radar-profile-pool is only supported by {sorted(PROFILE_POOL_DETECTORS)}, not {detector!r}"
            )
        if not radar_profile_pool.is_dir():
            raise typer.BadParameter(f"--radar-profile-pool is not a directory: {radar_profile_pool}")
    if radar_seed is not None and detector not in PROFILE_POOL_DETECTORS:
        raise typer.BadParameter(f"--radar-seed is only supported by {sorted(PROFILE_POOL_DETECTORS)}, not {detector!r}")
    if checkpoint is not None and detector not in CHECKPOINT_DETECTORS:
        raise typer.BadParameter(
            f"--checkpoint is only supported by {sorted(CHECKPOINT_DETECTORS)}, not {detector!r}"
        )
    if radar_quantization is not None:
        if detector not in QUANTIZATION_DETECTORS:
            raise typer.BadParameter(
                f"--radar-quantization is only supported by {sorted(QUANTIZATION_DETECTORS)}, not {detector!r}"
            )
        if radar_quantization not in QUANTIZATIONS:
            raise typer.BadParameter(
                f"--radar-quantization must be one of {QUANTIZATIONS}, got {radar_quantization!r}"
            )
    if radar_packed and detector not in PACKED_DETECTORS:
        raise typer.BadParameter(f"--radar-packed is only supported by {sorted(PACKED_DETECTORS)}, not {detector!r}")
    if mode is not None:
        if detector not in MODE_DETECTORS:
            raise typer.BadParameter(
                f"--mode is only supported by {sorted(MODE_DETECTORS)}, not {detector!r}"
            )
        if mode not in MODES_BY_DETECTOR[detector]:
            raise typer.BadParameter(
                f"--mode for {detector} must be one of {MODES_BY_DETECTOR[detector]}, got {mode!r}"
            )

    pinned_device = _pin_cuda_device(device)
    _require_cuda_if_requested(detector, pinned_device)
    dataset = _load_records(input_path)
    if text_column not in dataset.column_names:
        raise typer.BadParameter(
            f"column {text_column!r} not in {input_path}; columns={dataset.column_names}"
        )
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    if num_shards > 1:
        dataset = dataset.shard(
            num_shards=num_shards, index=shard_index, contiguous=True
        )

    spec = get_spec(detector)
    detector_kwargs: dict[str, object] = {}
    if spec.gpu and pinned_device is not None:
        detector_kwargs["device"] = pinned_device
    if spec.batch_size:
        detector_kwargs["batch_size"] = batch_size
    if score_threshold is not None:
        detector_kwargs["score_threshold"] = score_threshold
    if spec.modes:
        detector_kwargs["mode"] = mode if mode is not None else spec.modes[0]
    if spec.locale:
        detector_kwargs["locale"] = locale
    if spec.model_dir and model is not None:
        detector_kwargs["model_dir"] = model
    if spec.profile_filter and radar_profile_filter is not None:
        detector_kwargs["profile_filter"] = radar_profile_filter
    if spec.checkpoint and checkpoint is not None:
        detector_kwargs["checkpoint"] = checkpoint
    if spec.profile_pool and radar_profile_pool is not None:
        detector_kwargs["profile_pool"] = str(radar_profile_pool)
    if spec.profile_pool and radar_seed is not None:
        detector_kwargs["seed"] = radar_seed
    if spec.quantization and radar_quantization is not None:
        detector_kwargs["quantization"] = radar_quantization
    if spec.packed and radar_packed:
        detector_kwargs["packed"] = True

    scrubber = get_detector(detector, **detector_kwargs)
    # NVML is only opened for a run that actually holds a GPU; on CPU it would report a co-tenant's card.
    nvml = nvml_session(_nvml_device_index()) if metrics_csv is not None and _on_cuda(pinned_device) else None
    metered = (
        MeteredScrubber(scrubber, nvml.__enter__() if nvml is not None else None)
        if metrics_csv
        else None
    )
    active = metered if metered is not None else scrubber

    def _map_batch(batch: dict[str, list[object]]) -> dict[str, list[object]]:
        scrubbed, side_columns = active.scrub_batch_detailed(
            coerce_texts(batch[text_column])
        )
        return {SCRUBBED_COLUMN: scrubbed, **side_columns}

    map_kwargs: dict[str, object] = {
        "batched": True,
        "batch_size": batch_size,
        "desc": f"scrub[{scrubber.cache_key}]",
        "load_from_cache_file": False,
        "keep_in_memory": in_memory,
    }
    use_proc = num_proc if num_proc is not None and not spec.gpu else None
    if use_proc is not None and use_proc > 1:
        if metered is not None:
            raise typer.BadParameter(
                "--metrics-csv measures the in-process scrubber; drop --num-proc to use it"
            )
        map_kwargs["num_proc"] = use_proc

    input_columns = set(dataset.column_names)
    dataset = dataset.map(_map_batch, **map_kwargs)
    added_columns = [
        c
        for c in dataset.column_names
        if c not in input_columns and c != SCRUBBED_COLUMN
    ]
    columns = _output_columns(
        dataset, text_column, keep_all, keep_columns, added_columns
    )
    dataset = dataset.select_columns(columns)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".parquet":
        dataset.to_parquet(output)
    else:
        dataset.to_json(str(output))
    typer.echo(f"wrote {len(dataset):,} rows to {output}")
    if metered is not None and metrics_csv is not None:
        append_metrics_row(metrics_csv, metered.metrics_row(device=pinned_device or device))
        if nvml is not None:
            nvml.__exit__(None, None, None)
        typer.echo(f"appended telemetry to {metrics_csv}")


if __name__ == "__main__":
    app()
