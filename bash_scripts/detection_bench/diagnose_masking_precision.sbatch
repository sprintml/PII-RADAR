#!/usr/bin/env bash
# Where RADAR's masking precision goes: every false positive of the mask-coverage scorer on the complete-gold
# benchmarks with its facts, reconciled per document against the selection caches, then the gate-offset check.
# CPU only. Submit from the repository root:
#   sbatch bash_scripts/detection_bench/diagnose_masking_precision.sbatch
#       # full run -> data/detection_bench/eval/benchmarks/precision_diagnosis/
#   LIMIT=400 sbatch bash_scripts/detection_bench/diagnose_masking_precision.sbatch
#       # smoke run on the first 400 lines per benchmark
# Then build and execute the notebook:
#   python -m src.detection_bench.commands._build_masking_precision_nb
#   NOTEBOOK=notebooks/masking_precision_diagnosis.ipynb sbatch bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=precision_diag
#SBATCH --gres=gpu:0
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_precision_diagnosis.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
# One process per shard; keep the numeric libraries from spawning a thread pool each.
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

PYTHON_BIN=${PYTHON_BIN:-python}
WORKERS="${WORKERS:-16}"
ARGS=(--workers "$WORKERS")
CHECK_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    ARGS+=(--limit "$LIMIT")
    CHECK_ARGS+=(--limit "$LIMIT")
fi

echo "host=$(hostname) job=$SLURM_JOB_ID workers=$WORKERS limit=${LIMIT:-none}"
"$PYTHON_BIN" -m src.detection_bench.commands.diagnose_masking_precision run "${ARGS[@]}"
"$PYTHON_BIN" -m src.detection_bench.commands.diagnose_masking_precision check-gate-offsets "${CHECK_ARGS[@]}"

echo "finished diagnose_masking_precision"
