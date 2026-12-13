#!/usr/bin/env bash
# Matched-population engine comparison: every generative system timed on ONE shared sample of the seven
# external benchmarks, on `transformers` and on vLLM, so "how slow is the stock implementation" is read off
# the same documents on both engines rather than off two different populations.
#
# Why a sample at all. Four rows have no full-population transformers number and cannot get one: the
# Anonymizer 0.6B needed 21,540 s for 2,896 documents, so a full pass of the 172,034 is ~200 GPU-h per
# model. The three systems that DO have both engines at full population (OpenPipe, Privasis Cleaner 0.6B)
# stay on their full measurement and are re-timed here as well -- that pair is the control that says how far
# a sampled rate sits from the full-population one it is standing in for.
#
# The sample is evenly spaced WHOLE BATCHES, not evenly spaced documents, for the reason
# `bash_scripts/detection_bench/time_cost_anonymizer_transformers.sbatch` gives: `generate` pads every sequence in a batch to the
# longest one, and these files are locally length-correlated, so a document-strided sample pads harder than
# any batch a real pass would run and overstates the transformers cost. Blocks of `block_size` consecutive
# documents, aligned to the boundaries a full pass would use, keep sampling noise without that bias.
#
# BOTH engines read the SAME sample file. The block size that defines the sample is the transformers batch
# size (32, or 4 on the long-record benchmarks), while each engine still runs its own map batch size -- vLLM
# schedules internally, so its map batch only sets how many documents it sees at once and must not be
# allowed to change which documents those are.
#
# Sample sizes are a third of the 0.6B run's, which puts the worst task (Privasis Zero vanilla, 27 s/doc on
# the 0.6B) at ~1.5 h even if the 4B is 3x slower. Largest where the weight is: nemotron is 58 % of the
# 172,034 documents and pii-masking-300k 28 %.
#
# Outputs are throwaway and land under data/detection_bench/scrubbed/_cost_timing_matched_<engine>/, trees that
# `scrub_cost.pooling` reads under the MATCHED protocol -- they never supersede a published rate.
#
# Array layout: 10 (engine, tag) pairs x 7 benchmarks = 70 tasks, transformers first.
#   0-27   transformers: anonymizer_0_6b, anonymizer_1_7b, anonymizer_4b, privasis_cleaner_4b
#   28-69  vllm:         the same four, plus privasis_cleaner 0.6B and openpipe (the control pair)
# Resources differ per half and are overridden at submit (from the repository root), as the sibling timing jobs do:
#   sbatch --array=0-27%4 --mem=48G --time=03:00:00 bash_scripts/detection_bench/time_cost_engine_matched.sbatch
#   sbatch --array=28-69%4 --mem=24G --time=01:00:00 bash_scripts/detection_bench/time_cost_engine_matched.sbatch
# PYTHON_BIN overrides the transformers interpreter, VLLM_PYTHON_BIN the vLLM one (.venv-vllm, setup_vllm_venv.sh).
# MEMORY IS HOST RAM, NOT GPU (2026-09-24). The transformers half needs 48G and nothing less has worked:
# `from_pretrained` stages the checkpoint through host RAM and the safetensors pages are charged to the
# slurm cgroup, so the ceiling scales with checkpoint size, not with the batch. Measured peak RSS for the
# 0.6B (1.2 GB of shards) is 8.25 GB on EVERY benchmark -- a ~7 GB fixed floor plus the checkpoint, several
# times over. The 1.7B (3.3 GB) was OOM-killed at 20G and the 4B (7.6 GB) at 8G, both before the scrub bar
# ever started, i.e. at load; a task that dies there costs two minutes and produces nothing. The GPU side is
# never the constraint: the 0.6B peaks at 15.5 GB of the A40's 46 GB and the 4B at an estimated ~26 GB,
# because Qwen3 0.6B/1.7B share a KV geometry and the 4B only adds 36/28 layers.
# A finished task's output is skipped on resubmit, so a timed-out task can simply be resubmitted.
#
# A degraded card must be refused rather than its node excluded wholesale: one A40 (GPU-a7fa46cd, 7-10x slow
# and invisible to the visibility guard) is fatal for a timing run, while the healthy cards beside it are the
# ones actually free.
#SBATCH --job-name=cost_matched
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --array=0-69%4
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_cost_matched.log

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

SAMPLE_ROOT="outputs/detection_bench/tmp/cost_samples/matched"

# The seven external benchmarks the cost table pools over, with the sample size each is timed on.
BENCHMARKS=(nemotron_test pii_masking_300k_validation redact_full spy_legal spy_medical privasis_zero_hard privasis_zero_vanilla)
SAMPLES=(256 256 84 96 96 68 68)
N_INPUTS=${#BENCHMARKS[@]}

# One entry per reported row: "<engine> <detector> <tag> <mode-or-->".
PAIRS=(
    "transformers anonymizer_0_6b     anonymizer_0_6b              -"
    "transformers anonymizer_1_7b     anonymizer_1_7b              -"
    "transformers anonymizer_4b       anonymizer_4b                -"
    "transformers privasis_cleaner_4b privasis_cleaner_4b_replace  replace"
    "vllm         anonymizer_0_6b     anonymizer_0_6b              -"
    "vllm         anonymizer_1_7b     anonymizer_1_7b              -"
    "vllm         anonymizer_4b       anonymizer_4b                -"
    "vllm         privasis_cleaner_4b privasis_cleaner_4b_replace  replace"
    "vllm         privasis_cleaner    privasis_cleaner_replace     replace"
    "vllm         openpipe            openpipe                     tag"
)

task=${SLURM_ARRAY_TASK_ID}
if (( task >= ${#PAIRS[@]} * N_INPUTS )); then
    echo "no task $task (array holds $(( ${#PAIRS[@]} * N_INPUTS )))"
    exit 0
fi

benchmark="${BENCHMARKS[$(( task % N_INPUTS ))]}"
sample_size="${SAMPLES[$(( task % N_INPUTS ))]}"
read -r ENGINE DETECTOR TAG MODE <<<"${PAIRS[$(( task / N_INPUTS ))]}"

mode_args=()
if [[ "$MODE" != "-" ]]; then
    mode_args=(--mode "$MODE")
fi

# The privasis_zero_* records run to 45k chars and REDACT to 32k; those get the smaller block.
long_records=0
if [[ "$benchmark" == privasis_zero_* || "$benchmark" == redact_* ]]; then
    long_records=1
fi
# The block that DEFINES the sample is the transformers batch size, on both engines, so the two halves of a
# comparison read byte-identical inputs.
block_size=$(( long_records ? 4 : 32 ))
if [[ "$ENGINE" == "vllm" ]]; then
    PYTHON_BIN=${VLLM_PYTHON_BIN:-.venv-vllm/bin/python}
    batch_size=$(( long_records ? 64 : 256 ))
else
    PYTHON_BIN=${PYTHON_BIN:-python}
    batch_size="$block_size"
fi

source_input="data/detection_bench/benchmarks/${benchmark}/documents.jsonl"
input="${SAMPLE_ROOT}/${benchmark}/documents.jsonl"
output="data/detection_bench/scrubbed/_cost_timing_matched_${ENGINE}/${benchmark}/documents.${TAG}.jsonl"
mkdir -p "$(dirname "$input")" "$(dirname "$output")"

# Build the sample once; tasks for one benchmark race, so write a private temporary file and rename it in.
"$PYTHON_BIN" - "$source_input" "$input" "$sample_size" "$block_size" <<'PY'
import json
import os
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
size, block = int(sys.argv[3]), int(sys.argv[4])
if target.exists():
    print(f"sample exists: {target}")
    raise SystemExit(0)
# Only "\n" ends a record: JSON strings may carry U+0085, U+2028 and U+2029 raw, and `splitlines()`
# breaks on those -- it finds 47,768 "lines" in the 47,728-record pii-masking-300k file.
with source.open(encoding="utf-8", newline="\n") as handle:
    lines = [line for line in handle.read().split("\n") if line]
n_blocks = max(1, size // block)
starts = sorted(
    {
        min(round(i * len(lines) / block / n_blocks) * block, max(0, len(lines) - block))
        for i in range(n_blocks)
    }
)
picked = lines if size >= len(lines) else [line for start in starts for line in lines[start : start + block]]
for line in picked:
    json.loads(line)  # A sample that is not valid JSONL would fail much later, inside the scrub loop.
scratch = target.with_suffix(f".{os.getpid()}.tmp")
scratch.write_text("\n".join(picked) + "\n", encoding="utf-8")
os.replace(scratch, target)
print(f"sampled {len(picked)} of {len(lines)} in {len(starts)} blocks of {block} -> {target}")
PY

echo "host=$(hostname) job=$SLURM_JOB_ID task=$task gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "detector=$DETECTOR tag=$TAG engine=$ENGINE sample=$sample_size block=$block_size input=$input output=$output batch_size=$batch_size long_records=$long_records"

restart=${SLURM_RESTART_COUNT:-0}

_requeue_missing_gpu() {
    echo "ERROR: unusable GPU on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} restart=$restart"
    if (( restart >= 8 )); then
        echo "giving up after $restart GPU requeues"
        exit 1
    fi
    task_ref="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
    scontrol requeue "$task_ref"
    scontrol update JobId="$task_ref" ExcNodeList="$(hostname -s)" || true
    exit 0
}

# The degraded card: same requeue path, but the card works, so only its UUID gives it away.
DEGRADED_GPU_UUID="GPU-a7fa46cd"

gpu_list="$(nvidia-smi -L 2>&1 || true)"
echo "$gpu_list"
if [[ -z "$gpu_list" || "$gpu_list" == *"No devices found"* ]]; then
    _requeue_missing_gpu
fi
if [[ "$gpu_list" == *"$DEGRADED_GPU_UUID"* ]]; then
    echo "ERROR: landed on the degraded card $DEGRADED_GPU_UUID; a timing run cannot use it"
    _requeue_missing_gpu
fi
if ! "$PYTHON_BIN" -c "import torch, sys; ok=torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else None); sys.exit(0 if ok else 1)"; then
    _requeue_missing_gpu
fi

# The engine is chosen by which interpreter runs, so it is the one thing worth asserting: a transformers
# task that found vLLM importable would silently measure the wrong backend under the right filename.
"$PYTHON_BIN" -c "
import importlib.util, sys
has_vllm = importlib.util.find_spec('vllm') is not None
sys.exit(0 if has_vllm == ('$ENGINE' == 'vllm') else 1)
" || {
    echo "ERROR: $PYTHON_BIN does not match engine=$ENGINE (vLLM importability disagrees)"
    exit 1
}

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
status=$?

# Without this the script would print "finished" over an OOM kill or a CUDA error, and the next run would
# see no output file and silently redo the work while the log claimed success.
if (( status != 0 )); then
    echo "ERROR: run_scrub exited $status for $output"
    exit "$status"
fi
echo "finished $output"
