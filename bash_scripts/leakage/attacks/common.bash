#!/usr/bin/env bash
# Sourced by the leakage attack scripts after cd-ing to the repository root.
#
# Checkpoints come from bash_scripts/leakage/training/common.bash
# (leakage_output_dir, LEAKAGE_CHECKPOINT_FILENAME); results go to the roots of
# src/edit_regen/leakage/paths.py:
#   InfoRMIA:    evaluation_outputs/leakage/informia/<method>/<config>_ref_<i>/<dataset>.csv
#   extraction:  evaluation_outputs/leakage/extraction/<method>/<run>/<dataset>_extract_t<N>[_ep<k>][_nobracket].json
#
# Environment:
#   USERS_SOURCE  profiles JSON keyed by user_id [data/leakage/long_stories_short/profiles.json]
#   PYTHON_BIN    interpreter [the CISPA image's /opt/venv/bin/python, else .venv/bin/python, else python]

ATTACKS_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
# shellcheck source=../training/common.bash
source "$ATTACKS_DIR/../training/common.bash"

LEAKAGE_INFORMIA_ROOT=${LEAKAGE_INFORMIA_ROOT:-evaluation_outputs/leakage/informia}
LEAKAGE_EXTRACTION_ROOT=${LEAKAGE_EXTRACTION_ROOT:-evaluation_outputs/leakage/extraction}
USERS_SOURCE=${USERS_SOURCE:-data/leakage/long_stories_short/profiles.json}

if [[ -z ${PYTHON_BIN:-} ]]; then
    if [[ -x /opt/venv/bin/python ]]; then
        PYTHON_BIN=/opt/venv/bin/python
    elif [[ -x .venv/bin/python ]]; then
        PYTHON_BIN=.venv/bin/python
    else
        PYTHON_BIN=python
    fi
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
# Gated base models (google/gemma-3-1b-pt) read the token from the repository's
# HF file when the environment does not provide one.
if [[ -z ${HF_TOKEN:-} && -f HF ]]; then
    HF_TOKEN=$(tr -d '[:space:]' < HF)
    export HF_TOKEN
fi

# leakage_dataset_stem <config without _ref> [explicit stem]
# The stories a config trains on: its name without the architecture prefix
# (olmo_nemotron_presidio -> nemotron_presidio), as in the source's manifests.
leakage_dataset_stem() {
    if [[ -n ${2:-} ]]; then
        printf '%s\n' "$2"
    else
        printf '%s\n' "${1#*_}"
    fi
}

# leakage_extraction_file <stem> <max_new_tokens> <epoch> <ban "[": 0|1>
leakage_extraction_file() {
    local bracket=""
    [[ $4 == 1 ]] && bracket=_nobracket
    printf '%s_extract_t%s_ep%s%s.json\n' "$1" "$2" "$3" "$bracket"
}

# slurm_wrapper_resources: WRAPPER and RESOURCES (sbatch options) for CLUSTER.
slurm_wrapper_resources() {
    case "${CLUSTER:-cispa}" in
        cispa)
            WRAPPER=bash_scripts/cispa_run.bash
            RESOURCES=(--partition="${PARTITION:-tmp,xe8545,gpu}")
            ;;
        sprint)
            WRAPPER=bash_scripts/sprint_run.bash
            RESOURCES=(--partition="${PARTITION:-all}" --mem="${MEM:-32G}")
            ;;
        *)
            echo "CLUSTER must be cispa or sprint, got $CLUSTER" >&2
            return 2
            ;;
    esac
    RESOURCES+=(--nodes=1 --gres="gpu:${GPUS:-1}" --cpus-per-task="${CPUS:-8}" --time="${TIME:-1-00:00:00}")
    if [[ -n ${DEPENDENCY:-} ]]; then
        RESOURCES+=(--dependency="$DEPENDENCY")
    fi
}
