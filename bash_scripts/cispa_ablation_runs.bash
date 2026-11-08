#!/usr/bin/env bash
# Submit the `regen/ablation/*` training runs on CISPA, each cut at
# STOP_AT_STEP optimizer steps (`trainer.stop_at_step`): the learning-rate
# schedule and the data order are the full run's, only the run ends early.
# frames3/frames5 read the caches `bash_scripts/cispa_ablation_caches.bash`
# builds; submit them on their own, after those jobs:
# `DEPENDENCY=afterok:<job>:<job> bash $0 frames3`. frames30/frames100 read
# ip_regen_lora's factor-10 caches as they are and need no build; their time
# limits are longer, since the vocabulary projection runs over 3 and 10 times
# the factor-10 run's frames.
#
# Every run trains on 2 A100s and keeps the recipe's global batch of 128
# through accumulation: one 2-GPU slot on xe8545 or gpu (`node2`), or two
# 1-GPU slots on tmp (`tmp2`). The cluster is mostly single-GPU jobs, so two
# GPUs free up far sooner than a whole node; the architecture ablations take
# the larger xe8545/gpu pool and the loss sweep is split across both.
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
    "causal                 node2 2-00:00:00"
    "left_to_right_ce       node2 2-00:00:00"
    "unconditioned          node2 2-00:00:00"
    "frames3                node2 2-00:00:00"
    "frames5                node2 2-00:00:00"
    "frames30               node2 3-00:00:00"
    "frames100              node2 4-00:00:00"
    "qwen3_4b               node2 6-23:00:00"
    "loss_copy1_edit1       node2 2-00:00:00"
    "loss_copy0p1_edit0p1   node2 2-00:00:00"
    "loss_copy0p5_edit0p5   node2 2-00:00:00"
    "loss_copy2_edit2       tmp2  2-00:00:00"
    "loss_copy5_edit5       tmp2  2-00:00:00"
    "loss_copy10_edit10     tmp2  2-00:00:00"
    "loss_copy0p1_edit0p5   tmp2  2-00:00:00"
    "loss_copy0p1_edit5     tmp2  2-00:00:00"
    "loss_copy0p1_edit10    tmp2  2-00:00:00"
)

mkdir -p logs
for entry in "${RUNS[@]}"; do
    read -r preset layout limit <<< "$entry"
    if [[ $# -gt 0 && ! " $* " =~ " $preset " ]]; then
        continue
    fi
    case "$layout" in
        node2) resources=(--partition=xe8545,gpu --nodes=1 --gres=gpu:2 --cpus-per-task=16) ;;
        tmp2) resources=(--partition=tmp --nodes=2 --gres=gpu:1 --cpus-per-task=12) ;;
    esac
    if [[ -n ${DEPENDENCY:-} ]]; then
        resources+=(--dependency="$DEPENDENCY")
    fi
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
