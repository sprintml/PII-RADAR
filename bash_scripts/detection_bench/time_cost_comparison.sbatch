#!/usr/bin/env bash
# Timing-only re-runs for the cost-comparison table (`src.detection_bench.commands.cost_comparison_table`).
#
# Two rows of that table were measured under a protocol the other rows do not share, which made them
# incomparable:
#   * `radar_lora_2x` only ever ran inside the 09-19 packed jobs -- thirteen processes sharing one A40
#     or the fifteen-process gpu3 driver. A packed card hides
#     the transformers path's idle time, so the packed rate (~0.027 s/doc) is ~2.2x better than the same
#     architecture measured alone (`radar`, 0.0593 s/doc on nemotron), and only two of the seven
#     benchmarks were covered at all.
#   * Privasis Cleaner 0.6B ran on transformers while the 4B ran on vLLM, so the 4B came out 12.5x
#     FASTER than the smaller model. That gap is the backend, not the parameter count.
#   * OpenPipe (both rows) ran the model card's transformers `generate` at batch 4: two 1B models regenerating
#     every document, bound by per-step launch overhead, 3.5-4.6 s/doc. Its detection and replace runs
#     are the same two generations rendered differently, yet were timed separately and disagreed by 30 %.
# All are re-timed here one process per A40 over the same seven benchmarks every other row uses.
#
# The outputs are throwaway: they go under data/detection_bench/scrubbed/_cost_timing/ so the evaluated files these
# tags already own stay exactly as the eval scored them. Delete that tree once the table is rebuilt.
#
# Array layout: tasks 0-6 are radar_lora_2x (project venv, transformers + the local LoRA export), tasks
# 7-13 are privasis_cleaner 0.6B `--mode replace` from .venv-vllm, where GenerativeScrubber auto-selects
# the vLLM backend and writes the cache key `privasis_cleaner:nvidia/Privasis-Cleaner-0.6B:vllm:replace`,
# tasks 14-20 are openpipe in `tag` mode from .venv-vllm (two engines on the card, cache key
# `openpipe:vllm`; `src.detection_bench.commands.cost_comparison_table` reports that one measurement for both
# OpenPipe rows), and tasks 21-27 are OPF (`privacy_filter`) in its fast mode, one document at a time. The packed
# PII-RADAR path is timed through the PII-RADAR third:
# `RADAR_TAG=radar_final_packed RADAR_PACKED=1 RADAR_MODEL_DIR=... --array=0-6`.
# Budget from the comparable runs: ~3.5 GPU-h for the PII-RADAR third, ~6-18 for Privasis, ~15-30 for OpenPipe
# (nemotron alone is 100k documents, hence the 24 h limit). A finished task's output is skipped on resubmit,
# so `sbatch --array=14-20 bash_scripts/detection_bench/time_cost_comparison.sbatch` adds OpenPipe without redoing
# the others. Submit from the repository root. PYTHON_BIN overrides the project interpreter, VLLM_PYTHON_BIN the
# vLLM one (.venv-vllm, setup_vllm_venv.sh).
#SBATCH --job-name=cost_timing
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --array=0-27%4
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_cost_timing.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub outputs/detection_bench/scrub_metrics

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# run_scrub probes CUDA before the scrubber loads, so a forked vLLM EngineCore would die on re-init.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

TMP_ROOT="${TMPDIR:-/tmp}"
if [[ "$(df --output=avail -m "$TMP_ROOT" 2>/dev/null | tail -1 | tr -d ' ')" -lt 20480 ]]; then
    TMP_ROOT="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
fi
export HF_DATASETS_CACHE="$TMP_ROOT/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

# The same seven external benchmarks the table pools over, in the array order of the other benchmark jobs.
INPUTS=(
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
)
N_INPUTS=${#INPUTS[@]}

task=${SLURM_ARRAY_TASK_ID}
if (( task >= 4 * N_INPUTS )); then
    echo "no task $task (array holds $(( 4 * N_INPUTS )))"
    exit 0
fi
input="${INPUTS[$(( task % N_INPUTS ))]}"

stem="${input##*/}"; stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"
# The privasis_zero_* records run to 45k chars and REDACT to 32k; those get the smaller map batch.
long_records=0
if [[ "$parent" == privasis_zero_* || "$parent" == redact_* ]]; then
    long_records=1
fi

mode_args=()
if (( task < N_INPUTS )); then
    PYTHON_BIN=${PYTHON_BIN:-python}
    DETECTOR=radar
    # A later PII-RADAR checkpoint is timed through the same third: `RADAR_TAG=radar_final
    # RADAR_MODEL_DIR=outputs/hub/PII-RADAR-final_radar sbatch --array=0-6
    # bash_scripts/detection_bench/time_cost_comparison.sbatch`.
    TAG="${RADAR_TAG:-radar_lora_2x}"
    export RADAR_MODEL_DIR="${RADAR_MODEL_DIR:-outputs/hub/PII-RADAR-lora_2x}"
    # Same batch sizes as bash_scripts/detection_bench/run_scrub_benchmarks_radar.sbatch: one padded bidirectional
    # forward at two positions per token, so the long records get a small batch.
    batch_size=$(( long_records ? 4 : 32 ))
    # `RADAR_PACKED=1` times the packed path (one padding-free row per batch,
    # src/detection_bench/pii_detect/radar_packing.py). It needs .venv-vllm's PyTorch 2.10 for FlexAttention. Without
    # padding a bigger batch costs no extra compute, and batch 16 was the fastest on long documents
    # (outputs/detection_bench/radar_profile/a40/).
    if [[ "${RADAR_PACKED:-0}" == 1 ]]; then
        PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
        mode_args=(--radar-packed)
        batch_size=$(( long_records ? 16 : 32 ))
    fi
    model_note="model=$RADAR_MODEL_DIR packed=${RADAR_PACKED:-0}"
elif (( task < 2 * N_INPUTS )); then
    PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
    DETECTOR=privasis_cleaner
    TAG=privasis_cleaner_replace
    mode_args=(--mode replace)
    # Same batch sizes as bash_scripts/detection_bench/run_scrub_privasis_4b.sbatch, so the two Privasis rows differ
    # only in size.
    batch_size=$(( long_records ? 64 : 256 ))
    model_note="model=nvidia/Privasis-Cleaner-0.6B backend=vllm"
elif (( task < 3 * N_INPUTS )); then
    PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
    DETECTOR=openpipe
    TAG=openpipe
    # `tag` is the detection rendering; the generation is identical under `replace`, so one timing serves both rows.
    mode_args=(--mode tag)
    # vLLM schedules the batch internally, so the map batch only sets how many documents it sees at once.
    batch_size=$(( long_records ? 64 : 256 ))
    model_note="model=OpenPipe/Pii-Redact-Name+Pii-Redact-General backend=vllm"
else
    PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
    DETECTOR=privacy_filter
    TAG=privacy_filter
    # opf's Triton mixture-of-experts kernels need .venv-vllm's triton 3.6; they are ~10x faster than the
    # pure-torch path with the same spans (outputs/detection_bench/opf_batching/). Batch 1 keeps opf's exact
    # one-document output: padded batches change the spans of 2-3% of documents.
    export OPF_MOE_TRITON=1
    batch_size=1
    model_note="model=opf_privacy_filter moe=triton"
fi

output="data/detection_bench/scrubbed/_cost_timing/${parent}/${stem}.${TAG}.jsonl"
mkdir -p "$(dirname "$output")"

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$DETECTOR tag=$TAG $model_note input=$input output=$output batch_size=$batch_size long_records=$long_records"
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

# A short side script can ride on one task's GPU instead of queueing as its own job:
# `PRE_SCRIPT=bash_scripts/detection_bench/profile_radar_speedups.sbatch PRE_TASK=21 sbatch ...`. It runs before
# this task's own timing, so the two never share the card.
if [[ -n "${PRE_SCRIPT:-}" && "$task" == "${PRE_TASK:?PRE_SCRIPT needs PRE_TASK}" ]]; then
    echo "pre-script: $PRE_SCRIPT"
    bash "$PRE_SCRIPT" || echo "pre-script failed: $PRE_SCRIPT"
fi

if [[ -f "$output" ]]; then
    echo "skip: $output already exists"
    exit 0
fi

metrics_key="${output#data/detection_bench/scrubbed/}"
metrics_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
metrics_csv="${SCRUB_METRICS_DIR:-outputs/detection_bench/scrub_metrics}/${metrics_key//\//_}__${metrics_id}.csv"
mkdir -p "$(dirname "$metrics_csv")"
"$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
    --input "$input" \
    --detector "$DETECTOR" \
    "${mode_args[@]}" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --keep-all \
    --metrics-csv "$metrics_csv"

echo "finished $output"
