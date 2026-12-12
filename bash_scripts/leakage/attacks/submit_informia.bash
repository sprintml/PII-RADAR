#!/usr/bin/env bash
# Submit InfoRMIA for every treatment of a manifest as one Slurm array job (one
# GPU per treatment, informia_array.bash), through bash_scripts/cispa_run.bash
# (container) or bash_scripts/sprint_run.bash. Treatments whose CSVs all exist
# are left out; a treatment with a missing checkpoint fails its task.
#
#   bash bash_scripts/leakage/attacks/submit_informia.bash [--dry-run] <manifest>
#
#   bash bash_scripts/leakage/attacks/submit_informia.bash bash_scripts/leakage/training/manifests/olmo1b.txt
#   # after the 1-epoch trainings: DEPENDENCY=afterok:<train array job> bash ... <manifest>
#
# Manifest: "<method> <config without _ref> [<dataset stem>]" per line (# comments
# allowed); the training manifests serve as they are. Then link the control
# into each method that has no scenario0 entry of its own, for the analysis'
# transfer CSV:
#   bash bash_scripts/leakage/attacks/link_control.bash informia nemotron_short nemotron_short_random
#
# Environment (defaults in brackets): CLUSTER [cispa] | sprint   PARTITION
# [cispa: tmp,xe8545,gpu; sprint: all]   GPUS [1]   CPUS [8]   MEM [32G, sprint]
# TIME [1-00:00:00]   MAX_PARALLEL [8]   DEPENDENCY   NUM_REFS [4]   USERS_SOURCE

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
NUM_REFS=${NUM_REFS:-4}
MAX_PARALLEL=${MAX_PARALLEL:-8}
slurm_wrapper_resources

LOG_DIR=$LEAKAGE_LOG_ROOT/informia
mkdir -p "$LOG_DIR"
NAME=informia_$(basename "$MANIFEST" .txt)
TASKS="$REPOSITORY_ROOT/$LOG_DIR/${NAME}_$(date '+%Y%m%d_%H%M%S').txt"
: > "$TASKS"
skipped=0
while read -r method config stem _; do
    [[ -z ${method:-} || $method == \#* ]] && continue
    stem=$(leakage_dataset_stem "$config" "${stem:-}")
    done_refs=0
    for ((ref = 0; ref < NUM_REFS; ref++)); do
        result_dir="$LEAKAGE_INFORMIA_ROOT/$method/${config}_ref_${ref}"
        [[ -f "$result_dir/${stem}_members.csv" && -f "$result_dir/${stem}_non_members.csv" ]] \
            && done_refs=$((done_refs + 1))
    done
    if [[ $done_refs -eq $NUM_REFS ]]; then
        skipped=$((skipped + 1))
        continue
    fi
    echo "$method $config $stem" >> "$TASKS"
done < "$MANIFEST"

n_tasks=$(wc -l < "$TASKS")
echo "[submit] $n_tasks treatments to attack, $skipped already done (task manifest $TASKS)"
if [[ $n_tasks -eq 0 ]]; then
    rm -f "$TASKS"
    exit 0
fi

command=(
    sbatch --parsable --job-name="leak_${NAME}"
    --array="0-$((n_tasks - 1))%${MAX_PARALLEL}"
    "${RESOURCES[@]}"
    --output="$LOG_DIR/%x-%A_%a.out"
    "$WRAPPER" "$ATTACKS_DIR/informia_array.bash" "$TASKS"
)
if [[ $DRY_RUN -eq 1 ]]; then
    printf '%q ' "${command[@]}"
    echo
    cat "$TASKS"
    rm -f "$TASKS"
else
    echo "[submit] array job $("${command[@]}")"
fi
