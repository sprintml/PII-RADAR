#!/usr/bin/env bash
# Every checkpoint of PII-RADAR revision `radar_ckpts` over the seven benchmarks. The export ships the 26 checkpoints of
# run `new_ip_radar_ckpt` (the pii_radar recipe under seed 33243, saved every 781 steps, the last at step 20086)
# as trained tensors over one stock decoder; `run_scrub --checkpoint checkpoint-<step>` loads one of them and the
# output is written under the tag `radar_ckpts_<step>`:
# data/detection_bench/scrubbed/<benchmark>/documents.radar_ckpts_<step>.jsonl.
#
# The 182 runs (26 checkpoints x 7 benchmarks) form one list in checkpoint order, longest benchmark first. Every run is
# unsharded, so a document is conditioned on the same sampled profile at every checkpoint (and as in the unsharded
# pii_radar run); only the weights move. Each element of the 3-task array holds one GPU and runs WORKERS_PER_GPU
# workers on it; a worker claims the next unclaimed run with an atomic `mkdir` in a claims directory shared by the three
# elements (atomic over NFS as well), so the three GPUs drain one queue whichever nodes they land on.
# From the repository root, after `python -m src.radar.hub.export --revision radar_ckpts`:
#
#   sbatch bash_scripts/detection_bench/run_radar_checkpoints.sbatch
#   SCRUBBERS="$(python -c 'from src.detection_bench.common.scrubber_names import RADAR_CHECKPOINT_TAGS as t; print(*t)')" \
#       BENCHMARK_EVAL_GENERIC_WORDS=ignore \
#       sbatch --dependency=afterany:<array id> bash_scripts/detection_bench/warm_benchmark_eval.sbatch
#   BENCHMARK_EVAL_GENERIC_WORDS=ignore python -m src.detection_bench.commands.radar_checkpoint_curve
#
# The checkpoint tables ignore generic words inside gold (benchmarks/generic_tokens.py), so their caches are warmed
# and read under BENCHMARK_EVAL_GENERIC_WORDS=ignore; this job itself only scrubs and scores nothing.
#
# Resuming: finished outputs are skipped and the claims live under the array's own id, so a resubmission redoes only
# what is missing. A run writes `<output>.partial` and renames it once complete; an out-of-memory run retries at a
# quarter of its batch, then a single document. Workers pause while the repository's disk has less than MIN_FREE_GB
# free. PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=radar_ckpts
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/radar_ckpts_%A_%a.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
MODEL="${MODEL:-outputs/hub/PII-RADAR-radar_ckpts}"
TAG_PREFIX="radar_ckpts_"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-15}"
MIN_FREE_GB="${MIN_FREE_GB:-10}"
ARRAY_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
RUN_DIR="outputs/logs/detection_bench/scrub/radar_ckpts_$ARRAY_ID"
CLAIMS="$RUN_DIR/claims"
# Kept out of outputs/detection_bench/scrub_metrics itself, whose top-level CSVs feed the scrub cost report.
METRICS_DIR="outputs/detection_bench/scrub_metrics/radar_ckpts"
# The card that runs 7-10x slow without erroring (09-22); a slow element would sit on its claims.
DEGRADED_GPU="GPU-a7fa46cd"
MAX_REQUEUES=5
mkdir -p "$CLAIMS" "$METRICS_DIR"

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Fifteen processes on one card: torch's default thread pool would oversubscribe the allocation many times over.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "$(date +%F_%T) host=$(hostname) array=$ARRAY_ID task=$TASK_ID workers=$WORKERS_PER_GPU model=$MODEL"
gpu_list="$(nvidia-smi -L 2>&1 || true)"
echo "$gpu_list"
if [[ -z "$gpu_list" || "$gpu_list" == *"No devices found"* ]] \
    || ! "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    requeues_file="$RUN_DIR/requeues.$TASK_ID"
    requeues=$(( $(cat "$requeues_file" 2>/dev/null || echo 0) + 1 ))
    echo "$requeues" > "$requeues_file"
    echo "ERROR: no GPU visible on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} (requeue $requeues)"
    if (( requeues > MAX_REQUEUES )); then echo "giving up after $MAX_REQUEUES requeues"; exit 1; fi
    # By array-task id: the raw job id of one element equals the array id and would requeue the whole array.
    scontrol requeue "${ARRAY_ID}_${TASK_ID}"
    exit 0
fi
if [[ "$gpu_list" == *"$DEGRADED_GPU"* ]]; then
    echo "ERROR: landed on the degraded card $DEGRADED_GPU; leaving the queue to the other elements"
    exit 1
fi

# The steps come from the registered tags and must be exactly what the export ships.
STEPS=($("$PYTHON_BIN" - "$MODEL" <<'PY'
import json
import sys

from src.detection_bench.common.scrubber_names import RADAR_CHECKPOINT_STEPS

with open(f"{sys.argv[1]}/config.json", encoding="utf-8") as handle:
    shipped = json.load(handle)["checkpoints"]
expected = [f"checkpoint-{step}" for step in RADAR_CHECKPOINT_STEPS]
if shipped != expected:
    sys.exit(f"the export ships {shipped}, the registered tags expect {expected}")
print(*RADAR_CHECKPOINT_STEPS)
PY
))
if (( ${#STEPS[@]} == 0 )); then echo "ERROR: no checkpoint steps"; exit 1; fi
echo "steps: ${STEPS[*]}"

# benchmark|batch, longest first, so the long runs of a checkpoint start before its short ones. Batches as in the
# pii_radar run; fifteen of them on a 46 GB A40 peaked at 43 GB in the 09-24 radar_ip_gurom run.
BENCHMARKS=(
    "nemotron_test|16"
    "pii_masking_300k_validation|16"
    "redact_full|4"
    "spy_medical|8"
    "spy_legal|8"
    "privasis_zero_hard|2"
    "privasis_zero_vanilla|2"
)

# One arrow conversion per input and element, serially before the workers start: simultaneous first loads race on
# the same cache lock. `run_scrub --in-memory` keeps every scrubbed dataset off this cache, so it stays this size.
export HF_DATASETS_CACHE="$REPOSITORY_ROOT/outputs/detection_bench/tmp/hf_datasets_radar_ckpts_${ARRAY_ID}_${TASK_ID}"
mkdir -p "$HF_DATASETS_CACHE"
for spec in "${BENCHMARKS[@]}"; do
    "$PYTHON_BIN" -c "
import sys
from datasets import load_dataset
print('warmed', len(load_dataset('json', data_files=sys.argv[1], split='train')), sys.argv[1], flush=True)
" "data/detection_bench/benchmarks/${spec%%|*}/documents.jsonl"
done

disk_free_gb() { df -BG --output=avail "$REPOSITORY_ROOT" | tail -n 1 | tr -dc '0-9'; }

wait_for_disk() {
    local slot="$1" free
    free="$(disk_free_gb)"
    while (( free < MIN_FREE_GB )); do
        echo "$(date +%F_%T) task=$TASK_ID slot=$slot waiting: the repository's disk has ${free}G free (< ${MIN_FREE_GB}G)"
        sleep 300
        free="$(disk_free_gb)"
    done
}

run_item() {
    local step="$1" bench="$2" batch="$3" slot="$4"
    local tag="$TAG_PREFIX$step" b ok=0 started
    local out="data/detection_bench/scrubbed/$bench/documents.$tag.jsonl"
    local partial="$out.partial"
    local log="$RUN_DIR/$tag.$bench.log"
    local attempt="$RUN_DIR/.attempt.$TASK_ID.$slot"
    local batches=("$batch")
    (( batch / 4 > 1 )) && batches+=($(( batch / 4 )))
    (( batch > 1 )) && batches+=(1)
    for b in "${batches[@]}"; do
        started=$SECONDS
        echo "$(date +%F_%T) start task=$TASK_ID slot=$slot $tag $bench batch=$b"
        rm -f "$partial"
        if "$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
            --input "data/detection_bench/benchmarks/$bench/documents.jsonl" --detector radar --model "$MODEL" \
            --checkpoint "checkpoint-$step" --output "$partial" --device cuda:0 --batch-size "$b" --keep-all \
            --in-memory --metrics-csv "$METRICS_DIR/${bench}_documents.${tag}__${ARRAY_ID}.csv" > "$attempt" 2>&1 \
            && mv "$partial" "$out"
        then
            ok=1
        fi
        cat "$attempt" >> "$log"
        (( ok )) && break
        rm -f "$partial"
        grep -qi "out of memory" "$attempt" || break
        echo "$(date +%F_%T) OOM task=$TASK_ID slot=$slot $tag $bench at batch $b, retrying"
        sleep $(( RANDOM % 60 + 30 ))
    done
    rm -f "$attempt"
    if (( ok )); then
        echo "$(date +%F_%T) done task=$TASK_ID slot=$slot $tag $bench in $(( SECONDS - started ))s ($(wc -l < "$out") rows)"
    else
        echo "$(date +%F_%T) FAILED task=$TASK_ID slot=$slot $tag $bench, see $log"
        # One file per element: appends from several NFS clients to one file can interleave.
        echo "$tag $bench" >> "$RUN_DIR/failures.$TASK_ID.txt"
    fi
}

worker() {
    local slot="$1" step spec bench batch out
    for step in "${STEPS[@]}"; do
        for spec in "${BENCHMARKS[@]}"; do
            IFS='|' read -r bench batch <<< "$spec"
            out="data/detection_bench/scrubbed/$bench/documents.$TAG_PREFIX$step.jsonl"
            [[ -f "$out" ]] && continue
            mkdir "$CLAIMS/$TAG_PREFIX$step.$bench" 2>/dev/null || continue
            wait_for_disk "$slot"
            run_item "$step" "$bench" "$batch" "$slot"
        done
    done
}

pids=()
for (( slot = 0; slot < WORKERS_PER_GPU; slot++ )); do
    worker "$slot" &
    pids+=($!)
    # Staggered, so fifteen model loads do not hit the shared filesystems at once.
    sleep 5
done
wait "${pids[@]}"
# Not an EXIT trap: the workers' subshells must never be able to remove the cache under a running scrub.
rm -rf "$HF_DATASETS_CACHE"
echo "$(date +%F_%T) task=$TASK_ID drained the queue; failures: $(cat "$RUN_DIR"/failures.*.txt 2>/dev/null | wc -l)"
