#!/usr/bin/env bash
# Speed-ups for PII-RADAR against OPF, all on one A40 so every number shares the Table 6 hardware.
# PII-RADAR (`src.detection_bench.commands.profile_radar_stages`): the "old torch" interpreter (PYTHON_BIN; PyTorch
# 2.5.1 in the Table 6 setup) padded and sorted by length, then the "new torch" one (VLLM_PYTHON_BIN, .venv-vllm with
# PyTorch 2.10) padded and packed (one padding-free row per batch, FlexAttention) at two batch sizes.
# OPF (`src.detection_bench.commands.check_opf_batching`): its own one-document `redact` in fast mode
# (OPF_MOE_TRITON=1) on the same documents. Short = first 512 nemotron_test documents (batch 32), long = first 256
# privasis_zero_hard (batch 4). Submit from the repository root (Slurm does not create the log directory):
#     mkdir -p outputs/logs/detection_bench/radar_profile
#     sbatch bash_scripts/detection_bench/profile_radar_speedups.sbatch
# MODEL overrides the export (default: revision final_radar, `python -m src.radar.hub.export --revision final_radar`).
#SBATCH --job-name=radar_speedups
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --time=0:45:00
#SBATCH --output=outputs/logs/detection_bench/radar_profile/%j.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"

export HF_HUB_OFFLINE=1
export TMPDIR="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
export PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-python}
VLLM_PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
OUT=outputs/detection_bench/radar_profile/a40
MODEL="${MODEL:-outputs/hub/PII-RADAR-final_radar}"
mkdir -p "$TMPDIR" "$OUT"
# This script can also ride on a timing task (`PRE_SCRIPT` of time_cost_comparison.sbatch); whichever copy finishes
# first leaves this marker.
DONE_MARKER="$OUT/ALL_DONE"
if [[ -f "$DONE_MARKER" ]]; then
    echo "skip: $DONE_MARKER exists"
    exit 0
fi

echo "host=$(hostname) job=${SLURM_JOB_ID}"
# A faulty slot on some nodes makes nvidia-smi exit non-zero even when our GPU works.
nvidia-smi -L || true

radar() {
    local name=$1 python=$2 benchmark=$3 documents=$4 batch=$5
    shift 5
    echo "=== $name"
    "$python" -m src.detection_bench.commands.profile_radar_stages \
        --input "data/detection_bench/benchmarks/$benchmark/documents.jsonl" --model-dir "$MODEL" \
        --documents "$documents" --batch-size "$batch" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 \
        || echo "FAILED $name"
}

opf() {
    local name=$1 benchmark=$2 documents=$3
    echo "=== $name"
    OPF_MOE_TRITON=1 "$VLLM_PYTHON_BIN" -m src.detection_bench.commands.check_opf_batching \
        --input "data/detection_bench/benchmarks/$benchmark/documents.jsonl" --documents "$documents" --batch-sizes 1 \
        --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"
}

for size in short long; do
    if [[ $size == short ]]; then benchmark=nemotron_test documents=512 batch=32 bigger=64
    else benchmark=privasis_zero_hard documents=256 batch=4 bigger=16; fi
    radar "${size}_old_torch_padded" "$PYTHON_BIN" "$benchmark" "$documents" "$batch"
    radar "${size}_old_torch_sorted" "$PYTHON_BIN" "$benchmark" "$documents" "$batch" --sort-by-length
    radar "${size}_new_torch_padded" "$VLLM_PYTHON_BIN" "$benchmark" "$documents" "$batch"
    radar "${size}_new_torch_packed" "$VLLM_PYTHON_BIN" "$benchmark" "$documents" "$batch" --packed
    radar "${size}_new_torch_packed_b${bigger}" "$VLLM_PYTHON_BIN" "$benchmark" "$documents" "$bigger" --packed
    opf "${size}_opf_fast" "$benchmark" "$documents"
done
touch "$DONE_MARKER"
echo ALL_DONE
