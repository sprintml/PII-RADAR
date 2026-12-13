#!/usr/bin/env bash
# Measure what each GPU scrubber actually needs from the card: NVML utilization and peak memory over a
# short probe run, plus vLLM's own memory breakdown (INFO logging is on here, unlike the production
# runs). Array layout: task / 7 -> input (short then long records), task % 7 -> detector. From the repository root:
#
#   sbatch bash_scripts/detection_bench/measure_gpu_cost.sbatch
#   python -m src.detection_bench.commands.scrub_cost_report \
#       --metrics-dir outputs/detection_bench/scrub_metrics/probe --out-dir outputs/detection_bench/gpu_probe
#
# PYTHON_BIN overrides the project interpreter, VLLM_PYTHON_BIN the vLLM one (.venv-vllm, setup_vllm_venv.sh).
#SBATCH --job-name=gpu_cost_probe
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --array=0-13
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_gpu_cost_probe.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub outputs/detection_bench/gpu_cost_probe

TMP_ROOT="${TMPDIR:-/tmp}"
if [[ "$(df --output=avail -m "$TMP_ROOT" 2>/dev/null | tail -1 | tr -d ' ')" -lt 20480 ]]; then
    TMP_ROOT="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
fi
export HF_DATASETS_CACHE="$TMP_ROOT/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# The production runs silence vLLM; here its weights / KV-cache / activation split is the point.
export VLLM_LOGGING_LEVEL=INFO

# Short documents, then the 3-20k-char Privasis records: peak memory follows the longest prompt.
INPUTS=(
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
)
DETECTORS=(piiranha privacy_filter openpipe privasis_cleaner anonymizer_0_6b anonymizer_1_7b anonymizer_4b)
LIMIT="${PROBE_LIMIT:-32}"

n_det=${#DETECTORS[@]}
task=${SLURM_ARRAY_TASK_ID}
input="${INPUTS[$((task / n_det))]}"
detector="${DETECTORS[$((task % n_det))]}"

stem="${input##*/}"
stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"
long_records=0
if [[ "$parent" == privasis_zero_* ]]; then
    long_records=1
fi
output="outputs/detection_bench/gpu_cost_probe/${parent}.${detector}.jsonl"

# The batch sizes the production sbatch scripts use, since peak memory scales with them.
case "$detector" in
    piiranha) batch_size=32 ;;
    privacy_filter) batch_size=$(( long_records ? 4 : 32 )) ;;
    openpipe|privasis_cleaner) batch_size=4 ;;
    anonymizer_*) batch_size=$(( long_records ? 128 : 256 )) ;;
    *) echo "unknown detector $detector"; exit 1 ;;
esac

PYTHON_BIN=${PYTHON_BIN:-python}
if [[ "$detector" == anonymizer_* ]]; then
    PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
fi

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$detector input=$input output=$output batch_size=$batch_size limit=$LIMIT"
which "$PYTHON_BIN"
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

metrics_csv="${SCRUB_METRICS_DIR:-outputs/detection_bench/scrub_metrics/probe}/${parent}_${detector}__${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}.csv"
mkdir -p "$(dirname "$metrics_csv")"

rm -f "$output"
"$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
    --input "$input" \
    --detector "$detector" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --limit "$LIMIT" \
    --metrics-csv "$metrics_csv"

nvidia-smi --query-gpu=memory.used --format=csv
echo "finished $output"
