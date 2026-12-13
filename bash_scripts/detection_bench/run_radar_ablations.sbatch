#!/usr/bin/env bash
# One PII-RADAR ablation on one benchmark per array task. Line SLURM_ARRAY_TASK_ID + 1 of ITEMS reads
# "<variant> <benchmark> <batch>": export PII-RADAR-abl_<variant> (one of the 15 revisions `abl_*` of the final_radar
# recipe in src/radar/hub/releases.py, exported 10-09, every run stopped at step 7810) scrubs
# data/detection_bench/benchmarks/<benchmark>/documents.jsonl under the tag `radar_abl_<variant>`
# (`scrubber_names.RADAR_ABLATION_TAGS`). Each export ships one checkpoint, its `default_checkpoint`, which
# `run_scrub --model` loads without `--checkpoint`. Every run is unsharded with seed 0, so a document is conditioned on
# the same sampled profile under every conditioned ablation (and under the radar_ckpts tags).
#
# Why one short job per item: the cluster schedules first in, first out (every priority weight is 0) behind hundreds
# of older GPU tasks, so only the backfill scheduler can start these early, and it only fills a gap with a job whose time
# limit ends before the next reservation and whose memory fits what the node has left.
# `bash_scripts/detection_bench/submit_radar_ablations.sh` writes the item files and submits them as arrays sized by
# run time (one 0.6B process: Nemotron ~47 min, 300k ~23, REDACT ~26, SPY ~10, Privasis ~5; the Qwen3-4B ablation
# ~8x), then the eval warm and the ablation notebook.
#
# The outputs live under OUT_ROOT (an absolute path, so it can sit on a disk with room) in the same layout,
# <benchmark>/documents.<tag>.jsonl, and every finished file is symlinked into data/detection_bench/scrubbed/<benchmark>/,
# where the evaluation looks for it (the caches key on the resolved path; benchmark and tag are read off the link's own
# name). A finished item is skipped (a finished file whose link is missing is only re-linked); a run writes
# `<output>.partial.<job>` and renames it once it holds every input row; an out-of-memory run retries at a quarter of
# its batch, then a single document. A task without a usable GPU requeues itself (a slot that hands out a card
# nvidia-smi cannot see, "No devices found", included). PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=radar_abl
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/radar_abl_items/%x_%A_%a.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
# Where `python -m src.radar.hub.export --revision abl_<variant>` writes each ablation.
EXPORTS="${EXPORTS:-outputs/hub}"
OUT_ROOT="${OUT_ROOT:-$REPOSITORY_ROOT/outputs/detection_bench/scrubbed_items}"
ITEMS="${ITEMS:?set ITEMS to a file of '<variant> <benchmark> <batch>' lines}"
ARRAY_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"
LOG_DIR="outputs/logs/detection_bench/scrub/radar_abl_items"
# Kept out of outputs/detection_bench/scrub_metrics itself, whose top-level CSVs feed the scrub cost report.
METRICS_DIR="outputs/detection_bench/scrub_metrics/radar_abl"
# The card that runs 7-10x slow without erroring (09-22): a task there would run into its time limit.
DEGRADED_GPU="GPU-a7fa46cd"
MAX_REQUEUES=5
mkdir -p "$LOG_DIR" "$METRICS_DIR"

read -r variant bench batch < <(sed -n "$(( TASK_ID + 1 ))p" "$ITEMS")
if [[ -z "${variant:-}" || -z "${bench:-}" || -z "${batch:-}" ]]; then
    echo "ERROR: no item on line $(( TASK_ID + 1 )) of $ITEMS"
    exit 1
fi
tag="radar_abl_$variant"
model="$EXPORTS/PII-RADAR-abl_$variant"
input="data/detection_bench/benchmarks/$bench/documents.jsonl"
out="$OUT_ROOT/$bench/documents.$tag.jsonl"
link="data/detection_bench/scrubbed/$bench/documents.$tag.jsonl"
echo "$(date +%F_%T) host=$(hostname) job=$JOB_ID array=$ARRAY_ID task=$TASK_ID $tag $bench batch=$batch"

# `-e` follows the link: the run is finished and visible to the evaluation.
if [[ -e "$link" ]]; then
    echo "already done: $link"
    exit 0
fi
if [[ -f "$out" ]]; then
    ln -sfn "$out" "$link"
    echo "relinked $link -> $out"
    exit 0
fi

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

requeue_or_fail() {
    local reason="$1" requeues_file="$LOG_DIR/requeues.${ARRAY_ID}_${TASK_ID}" requeues
    requeues=$(( $(cat "$requeues_file" 2>/dev/null || echo 0) + 1 ))
    echo "$requeues" > "$requeues_file"
    echo "ERROR: $reason (requeue $requeues)"
    if (( requeues > MAX_REQUEUES )); then
        echo "giving up after $MAX_REQUEUES requeues"
        exit 1
    fi
    # By array-task id: the raw job id of one task equals the array id and would requeue the whole array.
    scontrol requeue "${ARRAY_ID}_${TASK_ID}"
    exit 0
}

gpu_list="$(nvidia-smi -L 2>&1 || true)"
echo "$gpu_list"
if [[ -z "$gpu_list" || "$gpu_list" == *"No devices found"* ]] \
    || ! "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    requeue_or_fail "no GPU visible on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
fi
if [[ "$gpu_list" == *"$DEGRADED_GPU"* ]]; then
    requeue_or_fail "landed on the degraded card $DEGRADED_GPU"
fi

# Its own arrow cache per job: `run_scrub --in-memory` keeps the scrubbed dataset off it.
export HF_DATASETS_CACHE="$REPOSITORY_ROOT/outputs/detection_bench/tmp/hf_datasets_radar_abl_$JOB_ID"
mkdir -p "$HF_DATASETS_CACHE" "$OUT_ROOT/$bench"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

partial="$out.partial.$JOB_ID"
attempt="$LOG_DIR/.attempt.$JOB_ID"
expected_rows="$(wc -l < "$input")"
batches=("$batch")
(( batch / 4 > 1 )) && batches+=($(( batch / 4 )))
(( batch > 1 )) && batches+=(1)
for b in "${batches[@]}"; do
    started=$SECONDS
    echo "$(date +%F_%T) start $tag $bench batch=$b"
    rm -f "$partial"
    "$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
        --input "$input" --detector radar --model "$model" --output "$partial" --device cuda:0 --batch-size "$b" \
        --keep-all --in-memory --metrics-csv "$METRICS_DIR/${bench}_documents.${tag}__${JOB_ID}.csv" 2>&1 \
        | tee "$attempt"
    status="${PIPESTATUS[0]}"
    if (( status == 0 )) && [[ -f "$partial" ]]; then
        rows="$(wc -l < "$partial")"
        if (( rows == expected_rows )); then
            mv "$partial" "$out" && ln -sfn "$out" "$link"
            rm -f "$attempt"
            echo "$(date +%F_%T) done $tag $bench in $(( SECONDS - started ))s ($rows rows) -> $link"
            exit 0
        fi
        echo "ERROR: $partial holds $rows rows, the input $expected_rows"
        break
    fi
    rm -f "$partial"
    grep -qi "out of memory" "$attempt" || break
    echo "$(date +%F_%T) OOM $tag $bench at batch $b, retrying"
done
rm -f "$partial" "$attempt"
echo "$(date +%F_%T) FAILED $tag $bench"
exit 1
