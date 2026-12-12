#!/usr/bin/env bash
# Sourced by the leakage training scripts: where a run's checkpoint lands.
#
#   1 epoch (InfoRMIA targets/refs):  outputs/leakage/<method>/<config>_ref_<idx>/
#   N epochs (greedy extraction):     outputs/leakage/<method>/<config>_ref_<idx>_ep<N>/
#                                     (+ epoch_<k>/ for each epoch in SAVE_EPOCHS)
#
# each holding non_lora_trainables.bin. outputs/leakage is MODELS_ROOT of
# src/edit_regen/leakage/paths.py; the 1-epoch layout is the source's
# models/<method>/<config>_ref_<idx>/.

LEAKAGE_MODELS_ROOT=${LEAKAGE_MODELS_ROOT:-outputs/leakage}
LEAKAGE_CHECKPOINT_FILENAME=non_lora_trainables.bin

# leakage_output_dir <method> <config without _ref> <reference_idx> <epochs>
leakage_output_dir() {
    local base="${LEAKAGE_MODELS_ROOT}/$1/$2_ref_$3"
    if [[ $4 == 1 ]]; then
        printf '%s\n' "$base"
    else
        printf '%s_ep%s\n' "$base" "$4"
    fi
}
