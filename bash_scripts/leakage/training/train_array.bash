#!/usr/bin/env bash
# Body of one Slurm array task: train the manifest line selected by the array
# index with train.bash. submit.bash writes the manifest and submits this
# through bash_scripts/{cispa,sprint}_run.bash.
#
#   bash bash_scripts/leakage/training/train_array.bash <task manifest> [finetune args...]
#
# Manifest: one training per line, "<method> <config without _ref> <reference_idx>".
# The line is SLURM_ARRAY_TASK_ID (or TASK_INDEX) + 1. EPOCHS, SAVE_EPOCHS,
# LOCAL_BATCH_SIZE, DEEPSPEED, ... reach train.bash through the environment.
# A checkpoint that already exists is skipped.

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
TRAINING_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$TRAINING_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$TRAINING_DIR/common.bash"

MANIFEST=${1:?usage: $0 <task manifest> [finetune args...]}
shift
IDX=${TASK_INDEX:-${SLURM_ARRAY_TASK_ID:?run as an array job or set TASK_INDEX}}
LINE=$(sed -n "$((IDX + 1))p" "$MANIFEST")
[[ -n $LINE ]] || { echo "manifest $MANIFEST has no line for index $IDX" >&2; exit 1; }
read -r METHOD CONFIG REF <<< "$LINE"

EPOCHS=${EPOCHS:-1}
OUTP_DIR=$(leakage_output_dir "$METHOD" "$CONFIG" "$REF" "$EPOCHS")
CKPT="$OUTP_DIR/$LEAKAGE_CHECKPOINT_FILENAME"
if [[ -f $CKPT ]]; then
    echo "[skip] already trained: $CKPT"
    exit 0
fi

echo "[task $IDX] method=$METHOD config=$CONFIG ref=$REF epochs=$EPOCHS" \
    "node=$(hostname) ($(date '+%F %T'))"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
EPOCHS=$EPOCHS OUTP_DIR=$OUTP_DIR \
    bash "$TRAINING_DIR/train.bash" "$METHOD" "$CONFIG" "$REF" "$@"

[[ -f $CKPT ]] || { echo "[task $IDX] finished without $CKPT" >&2; exit 1; }
echo "[task $IDX] done ($(date '+%F %T'))"
