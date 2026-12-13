#!/usr/bin/env bash
# nvidia/Privasis-Cleaner-4B over the seven external benchmarks, sharded so the sweep fits in a day.
#
# `SCRUB_MODE` picks the sanitization instruction and with it the output tag: `replace` (the default here, asking
# for fictitious same-type values) writes `privasis_cleaner_4b_replace`, `remove` writes `privasis_cleaner_4b` --
# the 4B counterparts of the 0.6B `privasis_cleaner_replace` / `privasis_cleaner` outputs.
#
# Two things make that possible at all. First the interpreter: `.venv-vllm` (the anonymizers' venv) gives
# GenerativeScrubber the vLLM backend, where the project venv only has transformers -- the 0.6B checkpoint spent
# 52 GPU-h on nemotron alone through one padded `model.generate` per batch. Second `--num-shards`, which cuts each
# input contiguously; `src.detection_bench.commands.merge_scrub_shards`
# (bash_scripts/detection_bench/merge_privasis_4b_shards.sbatch) stitches the parts back in index order afterwards.
#
# Array index order is priority order: the 15 benchmark shards are tasks 0-14 and the array runs exactly those.
# The story inputs stay in the table behind them (tasks 15-48, core story sets first, then mockaroo and the
# email-format `_at` / `_at_spaced` variants) so a later sweep only has to widen `--array`. Every task skips an
# output that already exists, so resubmitting the array resumes it. Submit from the repository root:
#     sbatch bash_scripts/detection_bench/run_scrub_privasis_4b.sbatch
#
# Smoke test: SCRUB_LIMIT=<rows> writes to data/detection_bench/scrubbed/_privasis_4b_smoke/ instead and leaves the
# real outputs alone, e.g.
#     sbatch --array=0 --export=ALL,SCRUB_LIMIT=256 bash_scripts/detection_bench/run_scrub_privasis_4b.sbatch
# PYTHON_BIN overrides the interpreter (default: .venv-vllm/bin/python at the repository root).
#SBATCH --job-name=privasis_4b
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --array=0-14%8
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_privasis_4b.log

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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# run_scrub probes CUDA before the scrubber loads, so a forked vLLM EngineCore would die on re-init.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PYTHON_BIN=${PYTHON_BIN:-.venv-vllm/bin/python}
DETECTOR=privasis_cleaner_4b
MODE="${SCRUB_MODE:-replace}"
TAG="$DETECTOR"
if [[ "$MODE" != "remove" ]]; then
    TAG="${DETECTOR}_${MODE}"
fi

# Shard counts are proportional to the input's text volume (~40 MB of JSON per shard).
INPUTS=(
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
    data/detection_bench/ours/external/privasis_english.json
    data/detection_bench/ours/external/privasis_non_english.json
    data/detection_bench/ours/external/openpii_english.json
    data/detection_bench/ours/external/openpii_non_english.json
    data/detection_bench/ours/all_filled_stories_english.json
    data/detection_bench/ours/all_filled_stories_multilingual.json
    data/detection_bench/mock/stories.json
    data/detection_bench/ours/filled_stories_olmo.json
    data/detection_bench/ours/external/mockaroo_world.json
    data/detection_bench/mock/stories_at.json
    data/detection_bench/mock/stories_at_spaced.json
    data/detection_bench/ours/filled_stories_olmo_at.json
    data/detection_bench/ours/filled_stories_olmo_at_spaced.json
)
SHARDS=(
    6   # nemotron_test        230 MB
    3   # redact_full           88 MB
    2   # pii_masking_300k      75 MB
    1   # spy_legal             16 MB
    1   # spy_medical           16 MB
    1   # privasis_zero_hard    11 MB
    1   # privasis_zero_vanilla  6 MB
    4   # privasis_english     163 MB
    4   # privasis_non_english 163 MB
    4   # openpii_english      163 MB
    4   # openpii_non_english  163 MB
    4   # all_filled_english   143 MB
    4   # all_filled_multiling 143 MB
    1   # mock stories          42 MB
    1   # olmo                   7 MB
    4   # mockaroo_world       162 MB
    1   # mock stories_at       42 MB
    1   # mock stories_at_spaced 42 MB
    1   # olmo_at                7 MB
    1   # olmo_at_spaced         7 MB
)

# Flatten (input, shard) into the array index; index order is the priority order above.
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
    out_dir="data/detection_bench/scrubbed/_privasis_4b_smoke/${parent}"
else
    out_dir="data/detection_bench/scrubbed/${parent}"
fi
if (( num_shards > 1 )); then
    output="${out_dir}/shards/${stem}.${TAG}.${shard_index}-of-${num_shards}.jsonl"
else
    output="${out_dir}/${stem}.${TAG}.jsonl"
fi
mkdir -p "$(dirname "$output")"

# The privasis_zero_* records run to 45k chars and REDACT to 32k; fewer prompts per map batch keeps the
# engine's queue from holding a whole shard's prompts at once. vLLM schedules within a batch either way.
batch_size=256
if [[ "$parent" == privasis_zero_* || "$parent" == redact_* ]]; then
    batch_size=64
fi

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$DETECTOR mode=$MODE tag=$TAG input=$input shard=$shard_index/$num_shards output=$output batch_size=$batch_size limit=${SCRUB_LIMIT:-none}"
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
    --mode "$MODE" \
    --output "$output" \
    --device cuda:0 \
    --batch-size "$batch_size" \
    --num-shards "$num_shards" \
    --shard-index "$shard_index" \
    "${limit_args[@]}" \
    --keep-all \
    --metrics-csv "$metrics_csv"

echo "finished $output"
