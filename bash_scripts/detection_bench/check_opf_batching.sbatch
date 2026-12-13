#!/usr/bin/env bash
# OPF batching check (`src.detection_bench.commands.check_opf_batching`): does the batched path give the same spans
# as opf's own one-document `redact`, how fast is it, and which batch sizes fit on one A40.
# Tasks: 0-1 the short nemotron_test documents, 2-3 the long privasis_zero_hard documents; even tasks use opf's
# pure-torch mixture-of-experts code, odd tasks its Triton kernels (OPF_MOE_TRITON=1, needs .venv-vllm's triton 3.6).
# Submit from the repository root (Slurm does not create the log directory):
#     mkdir -p outputs/logs/detection_bench/opf_batching
#     sbatch bash_scripts/detection_bench/check_opf_batching.sbatch
# PYTHON_BIN overrides the interpreter (default: .venv-vllm/bin/python at the repository root).
#SBATCH --job-name=opf_batching
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --time=3:00:00
#SBATCH --array=0-3
#SBATCH --output=outputs/logs/detection_bench/opf_batching/%A_%a.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"

export HF_HUB_OFFLINE=1
export TMPDIR="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
export PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-.venv-vllm/bin/python}
mkdir -p "$TMPDIR" outputs/detection_bench/opf_batching

task=${SLURM_ARRAY_TASK_ID}
if (( task < 2 )); then
    benchmark=nemotron_test
    documents=512
    batch_sizes=1,8,32,64,128,256,512
else
    benchmark=privasis_zero_hard
    documents=128
    batch_sizes=1,2,4,8,16,32,64,128
fi
export OPF_MOE_TRITON=$(( task % 2 ))

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${task} benchmark=$benchmark triton=$OPF_MOE_TRITON"
# A faulty slot on the node makes nvidia-smi exit non-zero even when our GPU works.
nvidia-smi -L || true
"$PYTHON_BIN" -m src.detection_bench.commands.check_opf_batching \
    --input "data/detection_bench/benchmarks/$benchmark/documents.jsonl" \
    --documents "$documents" \
    --batch-sizes "$batch_sizes" \
    --out "outputs/detection_bench/opf_batching/${benchmark}.triton${OPF_MOE_TRITON}.json"
