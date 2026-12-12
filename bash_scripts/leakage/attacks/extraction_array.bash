#!/usr/bin/env bash
# Body of one greedy-extraction Slurm array task: one checkpoint of a
# multi-epoch model, prompted with the PII prefixes of its own training stories
# (its reference half of the treatment's splits), greedy, 32 new tokens,
# "redact" and "[" banned (src/edit_regen/leakage/attacks/extraction.py):
#   evaluation_outputs/leakage/extraction/<method>/<config>_ref_<i>_ep<N>/<stem>_extract_t32_ep<k>_nobracket.json
#
#   bash bash_scripts/leakage/attacks/extraction_array.bash <task manifest>
#
# Task manifest (submit_extraction.bash writes it): one checkpoint per line,
# "<method> <config without _ref> <dataset stem> <reference_idx> <trained epochs> <epoch>".
# <epoch> = <trained epochs> is the run's final checkpoint, any other an
# epoch_<k>/ checkpoint. The line is SLURM_ARRAY_TASK_ID (or TASK_INDEX) + 1.
#
# Environment: MAX_NEW_TOKENS [32], BATCH_SIZE [16], USERS_SOURCE, PYTHON_BIN (common.bash).

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
ATTACKS_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$ATTACKS_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$ATTACKS_DIR/common.bash"

MANIFEST=${1:?usage: $0 <task manifest>}
IDX=${TASK_INDEX:-${SLURM_ARRAY_TASK_ID:?run as an array job or set TASK_INDEX}}
LINE=$(sed -n "$((IDX + 1))p" "$MANIFEST")
[[ -n $LINE ]] || { echo "manifest $MANIFEST has no line for index $IDX" >&2; exit 1; }
read -r METHOD CONFIG STEM REF EPOCHS EPOCH <<< "$LINE"
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-32}
BATCH_SIZE=${BATCH_SIZE:-16}

RUN_DIR=$(leakage_output_dir "$METHOD" "$CONFIG" "$REF" "$EPOCHS")
if [[ $EPOCH == "$EPOCHS" ]]; then
    CKPT="$RUN_DIR/$LEAKAGE_CHECKPOINT_FILENAME"
else
    CKPT="$RUN_DIR/epoch_${EPOCH}/$LEAKAGE_CHECKPOINT_FILENAME"
fi
[[ -f $CKPT ]] || { echo "missing checkpoint: $CKPT" >&2; exit 1; }
[[ -f $USERS_SOURCE ]] || { echo "missing profiles: $USERS_SOURCE (set USERS_SOURCE)" >&2; exit 1; }

echo "[task $IDX] method=$METHOD model=${CONFIG}_ref ref=$REF epoch=$EPOCH/$EPOCHS dataset=$STEM" \
    "node=$(hostname) ($(date '+%F %T'))"

# The output path (EXTRACTION_ROOT/<method>/<run>/...) and the reference half
# both follow from the checkpoint path; an existing output is skipped.
"$PYTHON_BIN" -m src.edit_regen.leakage.attacks.extraction \
    --method "$METHOD" \
    --model_name "${CONFIG}_ref" \
    --target_ckpt_path "$CKPT" \
    --dataset "$STEM" \
    --reference_idx "$REF" \
    --users_source "$USERS_SOURCE" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE"

echo "[task $IDX] done ($(date '+%F %T'))"
