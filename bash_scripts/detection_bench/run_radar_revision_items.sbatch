#!/usr/bin/env bash
# One PII-RADAR revision on one benchmark per array task. Line SLURM_ARRAY_TASK_ID + 1 of ITEMS reads
# "<benchmark> <batch>": export PII-RADAR-<REVISION> (written by `python -m src.radar.hub.export --revision <REVISION>`;
# `python -m src.radar.hub.demo --revision <REVISION>` loads the same directory) scrubs
# data/detection_bench/benchmarks/<benchmark>/documents.jsonl under the tag TAG (default `radar_<REVISION>`; see below). The
# export ships one checkpoint, its `default_checkpoint`, which `run_scrub --model` loads without `--checkpoint`. Every
# run is unsharded with seed 0, so a document is conditioned on the same sampled profile as under the other conditioned
# PII-RADAR tags.
#
# The same one-short-job-per-item layout as `bash_scripts/detection_bench/run_radar_ablations.sbatch`, for the same
# reason: the cluster schedules first in, first out behind hundreds of older GPU tasks, so only the backfill scheduler
# starts these early. `bash_scripts/detection_bench/submit_radar_revision.sh` writes the item files, submits a smoke
# test and the arrays sized by run time.
#
# PROFILE_POOL=<dir> samples the conditioning profiles from that pool cache instead of the export's own
# (`run_scrub --radar-profile-pool`), e.g. the 27-field pool the benchmaxx exports were trained against; give such a
# run its own TAG.
#
# Outputs go to OUT_ROOT/<benchmark>/documents.<TAG>.jsonl (default data/detection_bench/scrubbed, where the
# evaluation looks); an OUT_ROOT elsewhere is symlinked into data/detection_bench/scrubbed/<benchmark>/. A finished
# item is skipped; a run writes `<output>.partial.<job>` and renames it once it holds every input row; an out-of-memory
# run retries at a quarter of its batch, then a single document. A task without a usable GPU requeues itself (a slot
# that hands out a card nvidia-smi cannot see, "No devices found", included). PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=radar_rev
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/radar_revision_items/%x_%A_%a.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
# Where `python -m src.radar.hub.export` writes its exports.
EXPORTS="${EXPORTS:-outputs/hub}"
REVISION="${REVISION:?set REVISION to a PII-RADAR revision, e.g. benchmaxx}"
# `radar_<REVISION>`, except revision pii_radar (tag `pii_radar`) and multiperson (`pii_radar_multipersonal`), the
# names the evaluation, the notebooks and the figures know them by (as submit_radar_revision.sh derives it).
case "$REVISION" in
    pii_radar) DEFAULT_TAG=pii_radar ;;
    multiperson) DEFAULT_TAG=pii_radar_multipersonal ;;
    *) DEFAULT_TAG="radar_$REVISION" ;;
esac
TAG="${TAG:-$DEFAULT_TAG}"
MODEL="${MODEL:-$EXPORTS/PII-RADAR-$REVISION}"
OUT_ROOT="${OUT_ROOT:-data/detection_bench/scrubbed}"
PROFILE_POOL="${PROFILE_POOL:-}"
POOL_ARGS=()
if [[ -n "$PROFILE_POOL" ]]; then
    POOL_ARGS=(--radar-profile-pool "$PROFILE_POOL")
fi
# QUANTIZATION=int8|nf4 quantizes the export's decoder on load (`run_scrub --radar-quantization`); its own TAG.
QUANTIZATION="${QUANTIZATION:-}"
QUANT_ARGS=()
if [[ -n "$QUANTIZATION" ]]; then
    QUANT_ARGS=(--radar-quantization "$QUANTIZATION")
fi
ITEMS="${ITEMS:?set ITEMS to a file of '<benchmark> <batch>' lines}"
ARRAY_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"
LOG_DIR="outputs/logs/detection_bench/scrub/radar_revision_items"
# Kept out of outputs/detection_bench/scrub_metrics itself, whose top-level CSVs feed the scrub cost report.
METRICS_DIR="outputs/detection_bench/scrub_metrics/$TAG"
# The card that runs 7-10x slow without erroring (09-22): a task there would run into its time limit. The check reads
# every card of the node, so a run pinned to another card of that node by CUDA_VISIBLE_DEVICES overrides it
# (`DEGRADED_GPU=GPU-none`).
DEGRADED_GPU="${DEGRADED_GPU:-GPU-a7fa46cd}"
MAX_REQUEUES=5
mkdir -p "$LOG_DIR" "$METRICS_DIR"

read -r bench batch < <(sed -n "$(( TASK_ID + 1 ))p" "$ITEMS")
if [[ -z "${bench:-}" || -z "${batch:-}" ]]; then
    echo "ERROR: no item on line $(( TASK_ID + 1 )) of $ITEMS"
    exit 1
fi
input="data/detection_bench/benchmarks/$bench/documents.jsonl"
out="$OUT_ROOT/$bench/documents.$TAG.jsonl"
link="data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl"
echo "$(date +%F_%T) host=$(hostname) job=$JOB_ID array=$ARRAY_ID task=$TASK_ID $TAG $bench batch=$batch model=$MODEL pool=${PROFILE_POOL:-export} quant=${QUANTIZATION:-bf16}"

# `-e` follows a link: the run is finished and visible to the evaluation.
if [[ -e "$link" ]]; then
    echo "already done: $link"
    exit 0
fi
if [[ -f "$out" ]]; then
    ln -sfn "$(realpath "$out")" "$link"
    echo "relinked $link -> $out"
    exit 0
fi

# The export's remote code is copied under HF_MODULES_CACHE (default: inside HF_HOME); point it elsewhere when that
# disk is short of quota.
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
export HF_DATASETS_CACHE="$REPOSITORY_ROOT/outputs/detection_bench/tmp/hf_datasets_${TAG}_$JOB_ID"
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
    echo "$(date +%F_%T) start $TAG $bench batch=$b"
    rm -f "$partial"
    "$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
        --input "$input" --detector radar --model "$MODEL" --output "$partial" --device cuda:0 --batch-size "$b" \
        --keep-all --in-memory ${POOL_ARGS[@]+"${POOL_ARGS[@]}"} ${QUANT_ARGS[@]+"${QUANT_ARGS[@]}"} \
        --metrics-csv "$METRICS_DIR/${bench}_documents.${TAG}__${JOB_ID}.csv" 2>&1 \
        | tee "$attempt"
    status="${PIPESTATUS[0]}"
    if (( status == 0 )) && [[ -f "$partial" ]]; then
        rows="$(wc -l < "$partial")"
        if (( rows == expected_rows )); then
            mv "$partial" "$out"
            [[ "$(realpath "$out")" == "$(realpath -m "$link")" ]] || ln -sfn "$(realpath "$out")" "$link"
            rm -f "$attempt"
            echo "$(date +%F_%T) done $TAG $bench in $(( SECONDS - started ))s ($rows rows) -> $link"
            exit 0
        fi
        echo "ERROR: $partial holds $rows rows, the input $expected_rows"
        break
    fi
    rm -f "$partial"
    grep -qi "out of memory" "$attempt" || break
    echo "$(date +%F_%T) OOM $TAG $bench at batch $b, retrying"
done
rm -f "$partial" "$attempt"
echo "$(date +%F_%T) FAILED $TAG $bench"
exit 1
