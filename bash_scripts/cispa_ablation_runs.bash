#!/usr/bin/env bash
# Submit the `regen/ablation/*` training runs on CISPA, each cut at
# STOP_AT_STEP optimizer steps (`trainer.stop_at_step`): the learning-rate
# schedule and the data order are the full run's, only the run ends early.
# frames3/frames5 are left out until their caches exist
# (`bash_scripts/cispa_ablation_caches.bash`).
#
# Every run trains on 4 A100s at the recipe's global batch of 128: one 4-GPU
# node on xe8545 or gpu, or (the `tmp` rows) two 2-GPU nodes on tmp.
# Run it from the az6 checkout:
#
#   ssh lllogin "cd /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train && \
#       bash bash_scripts/cispa_ablation_runs.bash [--dry-run] [preset ...]"
#
# Naming presets submits only those.

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

STOP_AT_STEP=${STOP_AT_STEP:-7810}
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi

# preset  layout  time limit
RUNS=(
    "qwen3_4b               node4 6-00:00:00"
    "causal                 node4 2-00:00:00"
    "left_to_right_ce       node4 2-00:00:00"
    "unconditioned          node4 2-00:00:00"
    "loss_copy1_edit1       node4 2-00:00:00"
    "loss_copy0p1_edit0p1   node4 2-00:00:00"
    "loss_copy0p5_edit0p5   node4 2-00:00:00"
    "loss_copy2_edit2       node4 2-00:00:00"
    "loss_copy5_edit5       node4 2-00:00:00"
    "loss_copy10_edit10     tmp   2-00:00:00"
    "loss_copy0p1_edit0p5   tmp   2-00:00:00"
    "loss_copy0p1_edit5     tmp   2-00:00:00"
    "loss_copy0p1_edit10    tmp   2-00:00:00"
)

mkdir -p logs
for entry in "${RUNS[@]}"; do
    read -r preset layout limit <<< "$entry"
    if [[ $# -gt 0 && ! " $* " =~ " $preset " ]]; then
        continue
    fi
    case "$layout" in
        node4) resources=(--partition=xe8545,gpu --nodes=1 --gres=gpu:4 --cpus-per-task=32) ;;
        tmp) resources=(--partition=tmp --nodes=2 --gres=gpu:2 --cpus-per-task=16) ;;
    esac
    command=(
        sbatch --parsable --job-name="abl_${preset}" "${resources[@]}" --time="$limit"
        --output="logs/%x-%j.out"
        bash_scripts/cispa_run.bash "$REPOSITORY_ROOT/bash_scripts/train.bash"
        "preset=regen/ablation/${preset}" "+trainer.stop_at_step=${STOP_AT_STEP}"
    )
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '%q ' "${command[@]}"
        echo
    else
        echo "${preset}: job $("${command[@]}")"
    fi
done
