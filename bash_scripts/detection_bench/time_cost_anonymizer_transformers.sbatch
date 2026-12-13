#!/usr/bin/env bash
# Transformers-backend timings for the Anonymizer rows of the cost table
# (`outputs/detection_bench/cost_comparison_*.tex`).
#
# The Anonymizer checkpoints were served by vLLM from the start, so the transformers half of the cost
# table had no Anonymizer row at all. This job measures the same checkpoints on the stock
# `AutoModelForCausalLM.generate` path: `GenerativeScrubber` picks its backend by whether vLLM imports,
# so running from the project `.venv` (no vLLM) takes the transformers branch and writes the cache key
# `anonymizer_<size>:eternisai/Anonymizer-<size>:transformers:t0.3:p0.9:seed0`.
#
# A full pass would be ~200 GPU-h per model at transformers speeds, so each benchmark is timed on a
# sample of itself and the table mix-matches the result: each benchmark's own rate weighted by its FULL
# document count, the protocol the incomplete OpenPipe vLLM re-timing already uses. Sample sizes are
# largest where the weight is (nemotron is 58 % of the 172,034 documents, pii-masking-300k 28 %).
#
# The sample is evenly spaced WHOLE BATCHES, not evenly spaced documents. `generate` pads every sequence
# in a batch to the longest one and runs the batch for `max(prompt) + 256` steps, so its cost is set by
# the longest document in each batch -- and these files are locally length-correlated, so a batch of
# every-125th nemotron document pads to 2691 characters where a real consecutive batch pads to 2192.
# Timing document-strided samples would have overstated the transformers cost by ~23 % on the benchmark
# that carries most of the weight. Taking blocks of `batch_size` consecutive documents, aligned to the
# batch boundaries a full pass would use, makes every timed batch a batch the full run would have run,
# leaving sampling noise but no bias.
#
# Batch sizes follow `bash_scripts/detection_bench/time_cost_comparison.sbatch`: 32, dropping to 4 on the
# long-record benchmarks (privasis_zero_* run to 45k chars, REDACT to 32k), so the Anonymizer rows and the \ours row
# were measured under the same rule.
#
# Outputs are throwaway and land under data/detection_bench/scrubbed/_cost_timing_transformers/, a tree
# `src.detection_bench.commands.cost_comparison_table` does not match (it only knows `_cost_timing/`), so the
# published vLLM Anonymizer rows cannot be silently replaced by these.
#
# A degraded card must be refused rather than its node excluded wholesale: one A40 (GPU-a7fa46cd, 7-10x slow
# and invisible to the visibility guard) is fatal for a timing run, while the healthy cards beside it are the
# ones actually free. So a task that lands on the degraded UUID requeues itself off that node.
#
# The request is right-sized for backfill: every GPU on the cluster was held by jobs declaring UNLIMITED
# or multi-day limits, so a fat request waited days behind their reservations (24G/8c/4h was estimated to
# start four days out; 8G/4c/1h started in seconds). `--mem` and `--time` are overridden per half at
# submit: 8G/1 h for the 0.6B, 32G/4 h for the 4B. The 1.6 GB peak RSS in outputs/detection_bench/scrub_metrics is
# a vLLM number and does NOT carry over: `from_pretrained` stages the checkpoint through host RAM, so the 4B
# (7.6 GB of shards) is OOM-killed at 8 GB. Submit from the repository root:
#   sbatch --array=0-6%4 --mem=8G --time=01:00:00 bash_scripts/detection_bench/time_cost_anonymizer_transformers.sbatch
#   sbatch --array=7-13%4 --mem=32G --time=04:00:00 bash_scripts/detection_bench/time_cost_anonymizer_transformers.sbatch
# PYTHON_BIN overrides the interpreter; it must not have vLLM installed.
#SBATCH --job-name=cost_timing_tf
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --array=0-13%4
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_cost_timing_tf.log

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

TMP_ROOT="${TMPDIR:-/tmp}"
if [[ "$(df --output=avail -m "$TMP_ROOT" 2>/dev/null | tail -1 | tr -d ' ')" -lt 20480 ]]; then
    TMP_ROOT="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
fi
export HF_DATASETS_CACHE="$TMP_ROOT/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

PYTHON_BIN=${PYTHON_BIN:-python}
SAMPLE_ROOT="outputs/detection_bench/tmp/cost_samples"

# The seven external benchmarks the cost table pools over, with the sample size each is timed on.
BENCHMARKS=(nemotron_test pii_masking_300k_validation redact_full spy_legal spy_medical privasis_zero_hard privasis_zero_vanilla)
SAMPLES=(800 800 256 320 320 200 200)
N_INPUTS=${#BENCHMARKS[@]}
TAGS=(anonymizer_0_6b anonymizer_4b)

task=${SLURM_ARRAY_TASK_ID}
if (( task >= ${#TAGS[@]} * N_INPUTS )); then
    echo "no task $task (array holds $(( ${#TAGS[@]} * N_INPUTS )))"
    exit 0
fi

benchmark="${BENCHMARKS[$(( task % N_INPUTS ))]}"
sample_size="${SAMPLES[$(( task % N_INPUTS ))]}"
TAG="${TAGS[$(( task / N_INPUTS ))]}"
DETECTOR="$TAG"

long_records=0
if [[ "$benchmark" == privasis_zero_* || "$benchmark" == redact_* ]]; then
    long_records=1
fi
batch_size=$(( long_records ? 4 : 32 ))

source_input="data/detection_bench/benchmarks/${benchmark}/documents.jsonl"
input="${SAMPLE_ROOT}/${benchmark}/documents.b${batch_size}.jsonl"
output="data/detection_bench/scrubbed/_cost_timing_transformers/${benchmark}/documents.${TAG}.jsonl"
mkdir -p "$(dirname "$input")" "$(dirname "$output")"

# Build the sample once; the two model tasks for one benchmark may race, so write a private temporary
# file and rename it into place. The sample depends on the batch size, hence the per-batch-size path.
"$PYTHON_BIN" - "$source_input" "$input" "$sample_size" "$batch_size" <<'PY'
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
echo "detector=$DETECTOR tag=$TAG model=eternisai backend=transformers sample=$sample_size input=$input output=$output batch_size=$batch_size long_records=$long_records"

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
"$PYTHON_BIN" -c "import importlib.util, sys; sys.exit(1 if importlib.util.find_spec('vllm') else 0)" || {
    echo "ERROR: vLLM is importable in $PYTHON_BIN; this job must measure the transformers path"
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
