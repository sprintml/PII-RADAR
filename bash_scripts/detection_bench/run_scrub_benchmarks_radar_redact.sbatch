#!/usr/bin/env bash
# PII-RADAR under `--mode redact` over the external benchmarks: the same profile-conditioned run as radar mode, but
# against the gate-only `PII-RADAR-detection` export, and every flagged span is masked as `[MASKED_PII]` instead of
# rewritten (the detection export's own decode is degenerate and discarded); no ledger is written, so the eval
# judges the output as an untyped masker. Output tag `radar_redact` (dot-free, parsers do rsplit(".", 1)). Array
# layout: one task per input, all seven benchmarks.
# The export under RADAR_MODEL_DIR decides the checkpoint (default: the gate-only `outputs/hub/PII-RADAR-detection`);
# the wrapper's cache key names its lineage, so the telemetry rows of two exports never merge. An existing output is
# skipped: archive the old file first. Counterpart of `run_scrub_benchmarks_radar.sbatch`. Submit from the
# repository root:
#
#   sbatch bash_scripts/detection_bench/run_scrub_benchmarks_radar_redact.sbatch
#
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=bench_radar_redact
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-6
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_benchmarks_radar_redact.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

TMP_ROOT="${TMPDIR:-/tmp}"
if [[ "$(df --output=avail -m "$TMP_ROOT" 2>/dev/null | tail -1 | tr -d ' ')" -lt 20480 ]]; then
    TMP_ROOT="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
fi
export HF_DATASETS_CACHE="$TMP_ROOT/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
# The gate-only export written by `python -m src.radar.hub.export` from the detection checkpoint in this repository;
# `outputs/hub/PII-RADAR` works too (its gate is the same head, trained jointly with the CTC term).
export RADAR_MODEL_DIR="${RADAR_MODEL_DIR:-outputs/hub/PII-RADAR-detection}"

# The seven external benchmarks exported by src/detection_bench/commands/build_benchmark.py; the record schema
# carries the gold spans, so every run keeps all columns for the eval.
INPUTS=(
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN=${PYTHON_BIN:-python}

DETECTOR="radar"
DETECTOR_MODE="redact"
DETECTOR_TAG="${DETECTOR}_${DETECTOR_MODE}"

task=${SLURM_ARRAY_TASK_ID}
input="${INPUTS[$task]}"

stem="${input##*/}"
stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"
# The privasis_zero_* benchmarks are 3-20k-char records and REDACT runs to 8k; the others are short documents.
long_records=0
if [[ "$parent" == privasis_zero_* || "$parent" == redact_* ]]; then
    long_records=1
fi
output="data/detection_bench/scrubbed/${parent}/${stem}.${DETECTOR_TAG}.jsonl"

# The batch is one padded bidirectional forward at two positions per token, so the long records get a small one.
batch_size=$(( long_records ? 4 : 32 ))

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$DETECTOR_TAG model=$RADAR_MODEL_DIR input=$input output=$output batch_size=$batch_size long_records=$long_records"
which "$PYTHON_BIN"

restart=${SLURM_RESTART_COUNT:-0}

_requeue_missing_gpu() {
    echo "ERROR: no GPU visible on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} restart=$restart"
    if (( restart >= 8 )); then
        echo "giving up after $restart GPU requeues"
        exit 1
    fi
    # Requeue by array-task id: for the element whose raw job id equals the array id,
    # `scontrol requeue $SLURM_JOB_ID` would requeue the ENTIRE array, killing healthy tasks.
    task_ref="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
    scontrol requeue "$task_ref"
    # Steer the requeued task away from the node whose GPU slot just failed.
    scontrol update JobId="$task_ref" ExcNodeList="$(hostname -s)" || true
    exit 0
}

gpu_list="$(nvidia-smi -L 2>&1 || true)"
echo "$gpu_list"
if [[ -z "$gpu_list" || "$gpu_list" == *"No devices found"* ]]; then
    _requeue_missing_gpu
fi
if ! "$PYTHON_BIN" -c "import torch, sys; ok=torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else None); sys.exit(0 if ok else 1)"; then
    _requeue_missing_gpu
fi

if [[ -f "$output" ]]; then
    echo "skip: $output already exists"
    exit 0
fi

# One wall/CPU/GPU telemetry row for this run; src.detection_bench.commands.scrub_cost_report merges the per-task
# files.
metrics_key="${output#data/detection_bench/scrubbed/}"
metrics_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
metrics_csv="${SCRUB_METRICS_DIR:-outputs/detection_bench/scrub_metrics}/${metrics_key//\//_}__${metrics_id}.csv"
mkdir -p "$(dirname "$metrics_csv")"
"$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
    --input "$input" \
    --detector "$DETECTOR" \
    --mode "$DETECTOR_MODE" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --keep-all \
    --metrics-csv "$metrics_csv"

echo "finished $output"
