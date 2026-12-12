#!/usr/bin/env bash
# Submit greedy extraction for every treatment of a manifest as one Slurm array
# job, one checkpoint per task (extraction_array.bash), through
# bash_scripts/cispa_run.bash (container) or bash_scripts/sprint_run.bash.
# Checkpoints whose output exists are left out.
#
#   bash bash_scripts/leakage/attacks/submit_extraction.bash [--dry-run] <manifest>
#
# OLMo2 1B (Sec. 3.1, Tab. 16), the 20-epoch model 0 of each treatment at epochs 10, 15, 20:
#   CKPT_EPOCHS="10 15 20" bash bash_scripts/leakage/attacks/submit_extraction.bash \
#       bash_scripts/leakage/training/manifests/olmo1b.txt
# OLMo2 7B (Tab. 16):
#   EPOCHS=10 CKPT_EPOCHS="5 7 10" bash bash_scripts/leakage/attacks/submit_extraction.bash \
#       bash_scripts/leakage/training/manifests/olmo7b.txt
# Then link the control into each method without a scenario0 entry of its own:
#   bash bash_scripts/leakage/attacks/link_control.bash extraction nemotron_short nemotron_short_random
#
# Manifest: "<method> <config without _ref> [<dataset stem>]" per line (# comments
# allowed); the training manifests serve as they are.
#
# Environment (defaults in brackets): REFS [0]   EPOCHS [20]: the run's trained
# epochs, i.e. outputs/leakage/models/<method>/<config>_ref_<i>_ep<EPOCHS>/
# CKPT_EPOCHS [$EPOCHS]: the checkpoints to attack (epoch_<k>/ for k < EPOCHS)
# MAX_NEW_TOKENS [32]   CLUSTER [cispa] | sprint   PARTITION   GPUS [1]   CPUS [8]
# MEM [32G, sprint]   TIME [1-00:00:00]   MAX_PARALLEL [8]   DEPENDENCY   USERS_SOURCE

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
ATTACKS_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$ATTACKS_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$ATTACKS_DIR/common.bash"

DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi
MANIFEST=$(readlink -f "${1:?usage: $0 [--dry-run] <manifest>}")
REFS=${REFS:-0}
EPOCHS=${EPOCHS:-20}
CKPT_EPOCHS=${CKPT_EPOCHS:-$EPOCHS}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-32}
MAX_PARALLEL=${MAX_PARALLEL:-8}
export MAX_NEW_TOKENS
slurm_wrapper_resources

LOG_DIR=$LEAKAGE_LOG_ROOT/extraction
mkdir -p "$LOG_DIR"
NAME=extraction_$(basename "$MANIFEST" .txt)_ep${EPOCHS}
TASKS="$REPOSITORY_ROOT/$LOG_DIR/${NAME}_$(date '+%Y%m%d_%H%M%S').txt"
: > "$TASKS"
skipped=0
while read -r method config stem _; do
    [[ -z ${method:-} || $method == \#* ]] && continue
    stem=$(leakage_dataset_stem "$config" "${stem:-}")
    for ref in $REFS; do
        run=$(basename "$(leakage_output_dir "$method" "$config" "$ref" "$EPOCHS")")
        for epoch in $CKPT_EPOCHS; do
            output="$LEAKAGE_EXTRACTION_ROOT/$method/$run/$(leakage_extraction_file "$stem" "$MAX_NEW_TOKENS" "$epoch" 1)"
            if [[ -f $output ]]; then
                skipped=$((skipped + 1))
                continue
            fi
            echo "$method $config $stem $ref $EPOCHS $epoch" >> "$TASKS"
        done
    done
done < "$MANIFEST"

n_tasks=$(wc -l < "$TASKS")
echo "[submit] $n_tasks checkpoints to attack, $skipped already done (task manifest $TASKS)"
if [[ $n_tasks -eq 0 ]]; then
    rm -f "$TASKS"
    exit 0
fi

command=(
    sbatch --parsable --job-name="leak_${NAME}"
    --array="0-$((n_tasks - 1))%${MAX_PARALLEL}"
    "${RESOURCES[@]}"
    --output="$LOG_DIR/%x-%A_%a.out"
    "$WRAPPER" "$ATTACKS_DIR/extraction_array.bash" "$TASKS"
)
if [[ $DRY_RUN -eq 1 ]]; then
    printf '%q ' "${command[@]}"
    echo
    cat "$TASKS"
    rm -f "$TASKS"
else
    echo "[submit] array job $("${command[@]}")"
fi
