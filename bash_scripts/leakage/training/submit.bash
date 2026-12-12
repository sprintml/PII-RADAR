#!/usr/bin/env bash
# Submit the trainings of a treatments manifest as one Slurm array job: every
# (treatment, reference index) pair whose checkpoint does not exist yet becomes
# one array task (train_array.bash -> train.bash), launched through
# bash_scripts/cispa_run.bash (container) or bash_scripts/sprint_run.bash.
#
#   bash bash_scripts/leakage/training/submit.bash [--dry-run] <treatments manifest> [finetune args...]
#
# Treatments manifest: "<method> <config without _ref>" per line (# comments
# allowed); see manifests/. Run from a login node (CISPA) or any sprint node.
#
# InfoRMIA (Sec. 3.1): 4 models per treatment (reference_idx 0-3), 1 epoch:
#   bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt
# Greedy extraction, OLMo2 1B: model 0 of each treatment, 20 epochs, with the
# epoch 10 and 15 weights of Tab. 16 kept:
#   REFS=0 EPOCHS=20 SAVE_EPOCHS=10,15 TIME=2-00:00:00 \
#     bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo1b.txt
# OLMo2 7B (Appx. F InfoRMIA; Tab. 16 extraction with REFS=0 EPOCHS=10 SAVE_EPOCHS=5,7):
#   GPUS=4 PARTITION=tmp LOCAL_BATCH_SIZE=4 TIME=06:00:00 MAX_PARALLEL=6 \
#     bash bash_scripts/leakage/training/submit.bash bash_scripts/leakage/training/manifests/olmo7b.txt
#
# Environment (defaults in brackets):
#   CLUSTER [cispa] | sprint     REFS ["0 1 2 3"]      EPOCHS [1]   SAVE_EPOCHS []
#   GPUS [1]   LOCAL_BATCH_SIZE [1: 4096-token stories at micro-batch 4 run out
#   of memory on 40 GB A100s, so the source's 1-GPU arrays used 1 x 64 accumulation]
#   PARTITION [cispa: tmp,xe8545,gpu; sprint: all]   TIME [12:00:00]   CPUS [8]
#   MEM [64G, sprint only]   MAX_PARALLEL [16]   DEPENDENCY [sbatch --dependency]
#   DEEPSPEED (passed to train.bash)

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
TRAINING_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$TRAINING_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$TRAINING_DIR/common.bash"

DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi
TREATMENTS=${1:?usage: $0 [--dry-run] <treatments manifest> [finetune args...]}
shift
TREATMENTS=$(readlink -f "$TREATMENTS")

CLUSTER=${CLUSTER:-cispa}
REFS=${REFS:-0 1 2 3}
EPOCHS=${EPOCHS:-1}
SAVE_EPOCHS=${SAVE_EPOCHS:-}
GPUS=${GPUS:-1}
LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-1}
TIME=${TIME:-12:00:00}
CPUS=${CPUS:-8}
MAX_PARALLEL=${MAX_PARALLEL:-16}
export EPOCHS SAVE_EPOCHS LOCAL_BATCH_SIZE

case "$CLUSTER" in
    cispa)
        WRAPPER=bash_scripts/cispa_run.bash
        RESOURCES=(--partition="${PARTITION:-tmp,xe8545,gpu}")
        ;;
    sprint)
        WRAPPER=bash_scripts/sprint_run.bash
        RESOURCES=(--partition="${PARTITION:-all}" --mem="${MEM:-64G}")
        ;;
    *)
        echo "CLUSTER must be cispa or sprint, got $CLUSTER" >&2
        exit 2
        ;;
esac
RESOURCES+=(--nodes=1 --gres="gpu:$GPUS" --cpus-per-task="$CPUS" --time="$TIME")
if [[ -n ${DEPENDENCY:-} ]]; then
    RESOURCES+=(--dependency="$DEPENDENCY")
fi

LOG_DIR=$LEAKAGE_LOG_ROOT/train
mkdir -p "$LOG_DIR"
NAME=$(basename "$TREATMENTS" .txt)_ep${EPOCHS}
TASKS="$REPOSITORY_ROOT/$LOG_DIR/${NAME}_$(date '+%Y%m%d_%H%M%S').txt"
: > "$TASKS"
skipped=0
# treatment-major, so the models of one treatment finish (and can be attacked) together
while read -r method config _; do
    [[ -z ${method:-} || $method == \#* ]] && continue
    for ref in $REFS; do
        ckpt="$(leakage_output_dir "$method" "$config" "$ref" "$EPOCHS")/$LEAKAGE_CHECKPOINT_FILENAME"
        if [[ -f $ckpt ]]; then
            skipped=$((skipped + 1))
            continue
        fi
        echo "$method $config $ref" >> "$TASKS"
    done
done < "$TREATMENTS"

n_tasks=$(wc -l < "$TASKS")
echo "[submit] $n_tasks trainings to run, $skipped already trained (task manifest $TASKS)"
if [[ $n_tasks -eq 0 ]]; then
    rm -f "$TASKS"
    exit 0
fi

command=(
    sbatch --parsable --job-name="leak_${NAME}"
    --array="0-$((n_tasks - 1))%${MAX_PARALLEL}"
    "${RESOURCES[@]}"
    --output="$LOG_DIR/%x-%A_%a.out"
    "$WRAPPER" "$REPOSITORY_ROOT/bash_scripts/leakage/training/train_array.bash" "$TASKS"
    "$@"
)
if [[ $DRY_RUN -eq 1 ]]; then
    echo "EPOCHS=$EPOCHS SAVE_EPOCHS=$SAVE_EPOCHS LOCAL_BATCH_SIZE=$LOCAL_BATCH_SIZE"
    printf '%q ' "${command[@]}"
    echo
    cat "$TASKS"
    rm -f "$TASKS"
else
    echo "[submit] array job $("${command[@]}")"
fi
