#!/usr/bin/env bash
# Body of one InfoRMIA Slurm array task: the 4 (NUM_REFS) models of one
# treatment are loaded on one GPU and each is attacked as the target against
# the models outside its pair (src/edit_regen/leakage/attacks/informia.py), on
# the treatment's _members and _non_members datasets, writing
#   evaluation_outputs/leakage/informia/<method>/<config>_ref_<i>/<stem>_{members,non_members}.csv
#
#   bash bash_scripts/leakage/attacks/informia_array.bash <manifest> [line index]
#
# Manifest: "<method> <config without _ref> [<dataset stem>]" per line (# comments
# allowed), e.g. bash_scripts/leakage/training/manifests/olmo1b.txt; the stem
# defaults to the config without its architecture prefix. The line is the
# SLURM_ARRAY_TASK_ID-th (else the second argument) among non-comment lines.
# submit_informia.bash submits it through bash_scripts/{cispa,sprint}_run.bash.
# A treatment whose CSVs all exist is skipped.
#
# Sharded (one manifest line split over GPUs, then a CPU merge), as the source:
#   NUM_SHARDS=4 sbatch --array=0-3 --gres=gpu:1 bash_scripts/sprint_run.bash \
#       bash_scripts/leakage/attacks/informia_array.bash <manifest> <line index>
#   MERGE_SHARDS=4 sbatch --gres=gpu:0 bash_scripts/sprint_run.bash \
#       bash_scripts/leakage/attacks/informia_array.bash <manifest> <line index>
#
# Environment: NUM_REFS [4], BATCH_SIZE [1], USERS_SOURCE, PYTHON_BIN (common.bash).

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
ATTACKS_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$ATTACKS_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$ATTACKS_DIR/common.bash"

MANIFEST=${1:?usage: $0 <manifest> [line index]}
NUM_SHARDS=${NUM_SHARDS:-1}
MERGE_SHARDS=${MERGE_SHARDS:-}
if [[ $NUM_SHARDS -gt 1 || -n $MERGE_SHARDS ]]; then
    IDX=${2:?sharded runs need the manifest line index as the second argument}
    SHARD=${SLURM_ARRAY_TASK_ID:-0}
else
    IDX=${SLURM_ARRAY_TASK_ID:-${2:-0}}
    SHARD=0
fi
NUM_REFS=${NUM_REFS:-4}
BATCH_SIZE=${BATCH_SIZE:-1}

LINE=$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$MANIFEST" | sed -n "$((IDX + 1))p")
[[ -n $LINE ]] || { echo "manifest $MANIFEST has no line for index $IDX" >&2; exit 1; }
read -r METHOD CONFIG STEM <<< "$LINE"
STEM=$(leakage_dataset_stem "$CONFIG" "${STEM:-}")
OUTPUT_DIR="$LEAKAGE_INFORMIA_ROOT/$METHOD"

CKPTS=()
done_refs=0
for ((REF = 0; REF < NUM_REFS; REF++)); do
    CKPT="$(leakage_output_dir "$METHOD" "$CONFIG" "$REF" 1)/$LEAKAGE_CHECKPOINT_FILENAME"
    [[ -n $MERGE_SHARDS || -f $CKPT ]] || { echo "missing checkpoint: $CKPT" >&2; exit 1; }
    CKPTS+=("$CKPT")
    RESULT_DIR="$OUTPUT_DIR/${CONFIG}_ref_${REF}"
    if [[ -f "$RESULT_DIR/${STEM}_members.csv" && -f "$RESULT_DIR/${STEM}_non_members.csv" ]]; then
        done_refs=$((done_refs + 1))
    fi
done

COMMON=(
    --method "$METHOD"
    --model_name "${CONFIG}_ref"
    --dataset_names "${STEM}_members,${STEM}_non_members"
    --output_dir "$OUTPUT_DIR"
    --ckpt_paths "${CKPTS[@]}"
)

if [[ -n $MERGE_SHARDS ]]; then
    echo "[task $IDX] merging $MERGE_SHARDS shards: method=$METHOD model=${CONFIG}_ref"
    "$PYTHON_BIN" -m src.edit_regen.leakage.attacks.informia "${COMMON[@]}" \
        --users_source "$USERS_SOURCE" --merge_num_shards "$MERGE_SHARDS"
    echo "[task $IDX] done"
    exit 0
fi

if [[ $NUM_SHARDS -eq 1 && $done_refs -eq $NUM_REFS ]]; then
    echo "[skip] already done: $OUTPUT_DIR/${CONFIG}_ref_*"
    exit 0
fi
[[ -f $USERS_SOURCE ]] || { echo "missing profiles: $USERS_SOURCE (set USERS_SOURCE)" >&2; exit 1; }

echo "[task $IDX] method=$METHOD model=${CONFIG}_ref dataset=$STEM shard=$SHARD/$NUM_SHARDS" \
    "node=$(hostname) ($(date '+%F %T'))"
printf '[task %s] ckpt=%s\n' "$IDX" "${CKPTS[@]}"

"$PYTHON_BIN" -m src.edit_regen.leakage.attacks.informia "${COMMON[@]}" \
    --batch_size "$BATCH_SIZE" \
    --users_source "$USERS_SOURCE" \
    --shard_idx "$SHARD" \
    --num_shards "$NUM_SHARDS"

echo "[task $IDX] done ($(date '+%F %T'))"
