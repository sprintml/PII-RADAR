#!/usr/bin/env bash
# Sourced by every leakage driver (directly, through ../attacks/common.bash, or
# by ../data/fetch_inputs.bash), after cd-ing to the repository root: the one
# place the drivers' roots are set. They mirror src/edit_regen/leakage/paths.py:
#
#   LEAKAGE_INPUT_ROOT   data/leakage      inputs fetched from elsewhere (INPUT_ROOT)
#   LEAKAGE_OUTPUT_ROOT  outputs/leakage   everything the pipeline writes (OUTPUT_ROOT):
#     LEAKAGE_SPLITS_ROOT  <output root>/splits   member / non-member splits (SPLITS_ROOT)
#     LEAKAGE_MODELS_ROOT  <output root>/models   checkpoints (MODELS_ROOT)
#     informia/, extraction/                      attack outputs (../attacks/common.bash)
#     results/                                    analysis (RESULTS_ROOT; Python defaults only)
#   LEAKAGE_LOG_ROOT     outputs/logs/leakage      Slurm logs, after the repository's outputs/logs/<topic>/
#                                          convention; the #SBATCH --output lines of the
#                                          sbatch-submitted scripts spell it out, since
#                                          they cannot read variables
#
# A run's checkpoint lands in
#   1 epoch (InfoRMIA targets/refs):  <models root>/<method>/<config>_ref_<idx>/
#   N epochs (greedy extraction):     <models root>/<method>/<config>_ref_<idx>_ep<N>/
#                                     (+ epoch_<k>/ for each epoch in SAVE_EPOCHS)
# each holding non_lora_trainables.bin; the 1-epoch layout is the source's
# models/<method>/<config>_ref_<idx>/.

LEAKAGE_INPUT_ROOT=${LEAKAGE_INPUT_ROOT:-data/leakage}
LEAKAGE_OUTPUT_ROOT=${LEAKAGE_OUTPUT_ROOT:-outputs/leakage}
LEAKAGE_SPLITS_ROOT=${LEAKAGE_SPLITS_ROOT:-$LEAKAGE_OUTPUT_ROOT/splits}
LEAKAGE_MODELS_ROOT=${LEAKAGE_MODELS_ROOT:-$LEAKAGE_OUTPUT_ROOT/models}
LEAKAGE_LOG_ROOT=${LEAKAGE_LOG_ROOT:-outputs/logs/leakage}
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
