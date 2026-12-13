#!/usr/bin/env bash
# GPU scrubbers over the seven external benchmarks: privacy_filter, privasis_cleaner, openpipe.
# Array layout: task / 3 -> input, task % 3 -> detector. Nemotron test (100k docs) with the two
# generative scrubbers is the long pole (~2-3 days each), hence the 7-day limit. Submit from the repository root
# (or through submit_benchmarks.sh):
#
#   sbatch bash_scripts/detection_bench/run_scrub_benchmarks_gpu.sbatch
#
# PYTHON_BIN overrides the project interpreter, VLLM_PYTHON_BIN the vLLM one (.venv-vllm, setup_vllm_venv.sh).
#SBATCH --job-name=bench_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --array=0-20
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_benchmarks_gpu.log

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

DETECTORS=(privacy_filter privasis_cleaner openpipe)

n_det=${#DETECTORS[@]}
task=${SLURM_ARRAY_TASK_ID}
input="${INPUTS[$((task / n_det))]}"
detector="${DETECTORS[$((task % n_det))]}"

stem="${input##*/}"
stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"
# The privasis_zero_* benchmarks are 3-20k-char records and REDACT runs to 8k; the others are short documents.
long_records=0
if [[ "$parent" == privasis_zero_* || "$parent" == redact_* ]]; then
    long_records=1
fi
output="data/detection_bench/scrubbed/${parent}/${stem}.${detector}.jsonl"

case "$detector" in
    privacy_filter) batch_size=$(( long_records ? 4 : 32 )) ;;
    privasis_cleaner) batch_size=4 ;;
    openpipe)
        # OpenPipe runs its two 1B checkpoints as vLLM engines from .venv-vllm; vLLM schedules the batch
        # internally, so the map batch only sets how many documents it sees at once.
        PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        batch_size=$(( long_records ? 64 : 256 ))
        ;;
    *) echo "unknown detector $detector"; exit 1 ;;
esac

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$detector input=$input output=$output batch_size=$batch_size"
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
    --detector "$detector" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --keep-all \
    --metrics-csv "$metrics_csv"

echo "finished $output"
