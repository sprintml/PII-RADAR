#!/usr/bin/env bash
# CPU scrubbers over the seven external benchmarks: presidio, presidio at score threshold 0.7, scrubadub.
# Array layout: task / 3 -> input, task % 3 -> detector. Submit from the repository root (or through
# submit_benchmarks.sh, which creates the log directory):
#
#   sbatch bash_scripts/detection_bench/run_scrub_benchmarks_cpu.sbatch
#
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=bench_cpu
#SBATCH --gres=gpu:0
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-20
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_benchmarks_cpu.log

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


INPUTS=(
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
)
# One thread per Dataset.map worker; spacy/BLAS otherwise fan out per process and oversubscribe the node.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PYTHON_BIN=${PYTHON_BIN:-python}

DETECTORS=(presidio presidio_t07 scrubadub)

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

extra_args=()
case "$detector" in
    presidio) batch_size=16; num_proc=8 ;;
    presidio_t07) batch_size=16; num_proc=8; detector=presidio; extra_args=(--score-threshold 0.7) ;;
    scrubadub) batch_size=32; num_proc=8 ;;
    *) echo "unknown detector $detector"; exit 1 ;;
esac

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task"
echo "detector=$detector input=$input output=$output batch_size=$batch_size num_proc=$num_proc extra=${extra_args[*]:-}"
which "$PYTHON_BIN"

if [[ -f "$output" ]]; then
    echo "skip: $output already exists"
    exit 0
fi

"$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
    --input "$input" \
    --detector "$detector" \
    --output "$output" \
    --device cpu \
    --batch-size "$batch_size" \
    --num-proc "$num_proc" \
    --keep-all \
    "${extra_args[@]}"

echo "finished $output"
