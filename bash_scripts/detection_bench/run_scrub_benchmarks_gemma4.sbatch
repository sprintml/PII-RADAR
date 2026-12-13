#!/usr/bin/env bash
# Zero-shot Gemma 4 E4B (`gemma4_e4b`, src/detection_bench/pii_detect/prompted_llm_vllm.py) over the seven external
# benchmarks.
#
# The model answers the shared prompted-LLM prompt with a JSON entity list under vLLM structured outputs; the masker
# output masks every occurrence as `[MASKED_*]` and keeps the list (with the model's own replacements) in side
# columns, from which `bash_scripts/detection_bench/finish_prompted_llm.sbatch` merges the shards and derives the
# `gemma4_e4b_replace` twin. GEMMA_HUB_CACHE points HF_HUB_CACHE at a separate hub cache when the weights live
# outside the default one.
#
# Array index order is priority order over (benchmark, shard); every task skips an output that already exists, so
# resubmitting the array resumes it. Submit from the repository root:
#     sbatch bash_scripts/detection_bench/run_scrub_benchmarks_gemma4.sbatch
# Smoke test, the first rows of each benchmark unsharded (array index = benchmark), written to
# data/detection_bench/scrubbed/_gemma4_smoke/ instead:
#     sbatch --array=0-6%4 --export=ALL,SCRUB_LIMIT=50 bash_scripts/detection_bench/run_scrub_benchmarks_gemma4.sbatch
# The generic-prompt ablation (`gemma4_e4b_generic`) writes outside data/detection_bench/scrubbed, so the evals never
# list it:
#     sbatch --job-name=gemma4_generic --output=outputs/logs/detection_bench/scrub/%A_%a_gemma4_e4b_generic.log \
#         --export=ALL,TAG=gemma4_e4b_generic,OUT_ROOT=data/detection_bench/ablations/prompt_generic,SCRUB_METRICS_DIR=outputs/detection_bench/ablations/prompt_generic/scrub_metrics \
#         bash_scripts/detection_bench/run_scrub_benchmarks_gemma4.sbatch
# PYTHON_BIN overrides the interpreter (default: .venv-vllm/bin/python at the repository root).
#SBATCH --job-name=gemma4_e4b
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --array=0-11%8
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_gemma4_e4b.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

if [[ -n "${GEMMA_HUB_CACHE:-}" ]]; then
    export HF_HUB_CACHE="$GEMMA_HUB_CACHE"
fi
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
# run_scrub probes CUDA before the scrubber loads, so a forked vLLM EngineCore would die on re-init.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"

PYTHON_BIN=${PYTHON_BIN:-.venv-vllm/bin/python}
TAG="${TAG:-gemma4_e4b}"
OUT_ROOT="${OUT_ROOT:-data/detection_bench/scrubbed}"

INPUTS=(
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
)
SHARDS=(
    4   # nemotron_test        100k docs, 23.5M tokens
    2   # redact_full           13k docs,  9.6M tokens
    2   # pii_masking_300k      48k docs,  6.9M tokens
    1   # spy_legal
    1   # spy_medical
    1   # privasis_zero_hard
    1   # privasis_zero_vanilla
)

task_input=()
task_shard=()
task_total=()
for i in "${!INPUTS[@]}"; do
    total=${SHARDS[$i]}
    for ((s = 0; s < total; s++)); do
        task_input+=("${INPUTS[$i]}")
        task_shard+=("$s")
        task_total+=("$total")
    done
done

task=${SLURM_ARRAY_TASK_ID}
if [[ -n "${SCRUB_LIMIT:-}" ]]; then
    # Smoke runs take the first SCRUB_LIMIT rows of benchmark `task`, unsharded.
    if (( task >= ${#INPUTS[@]} )); then
        echo "no smoke task $task (${#INPUTS[@]} benchmarks)"
        exit 0
    fi
    task_input=("${INPUTS[$task]}")
    task_shard=(0)
    task_total=(1)
    task=0
fi
if (( task >= ${#task_input[@]} )); then
    echo "no task $task (array holds ${#task_input[@]})"
    exit 0
fi
input="${task_input[$task]}"
shard_index="${task_shard[$task]}"
num_shards="${task_total[$task]}"

stem="${input##*/}"
stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"

limit_args=()
if [[ -n "${SCRUB_LIMIT:-}" ]]; then
    limit_args=(--limit "$SCRUB_LIMIT")
    out_dir="${OUT_ROOT}/_gemma4_smoke/${parent}"
else
    out_dir="${OUT_ROOT}/${parent}"
fi
if (( num_shards > 1 )); then
    output="${out_dir}/shards/${stem}.${TAG}.${shard_index}-of-${num_shards}.jsonl"
else
    output="${out_dir}/${stem}.${TAG}.jsonl"
fi
mkdir -p "$(dirname "$output")"

# Long records (privasis_zero_* up to 20k chars, REDACT 11k) get fewer prompts per map batch.
batch_size=256
if [[ "$parent" == privasis_zero_* || "$parent" == redact_* ]]; then
    batch_size=128
fi

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "tag=$TAG input=$input shard=$shard_index/$num_shards output=$output batch_size=$batch_size limit=${SCRUB_LIMIT:-none}"

restart=${SLURM_RESTART_COUNT:-0}

_requeue_missing_gpu() {
    echo "ERROR: no GPU visible on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} restart=$restart"
    if (( restart >= 8 )); then
        echo "giving up after $restart GPU requeues"
        exit 1
    fi
    # Requeue by array-task id: `scontrol requeue $SLURM_JOB_ID` on the array's own id would requeue every task.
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
    --detector "$TAG" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --num-shards "$num_shards" \
    --shard-index "$shard_index" \
    "${limit_args[@]}" \
    --keep-all \
    --metrics-csv "$metrics_csv"

echo "finished $output"
