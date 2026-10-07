#!/usr/bin/env bash

# Run the fixed-threshold detection benchmarks, one task per allocated GPU.
#
#   sbatch --nodes=2 bash_scripts/jureca_run.bash \
#       bash_scripts/regen_detection_multigpu.bash \
#       experiment_name=regen_ignore \
#       evaluation.output_dir=evaluation_outputs/regen_ignore_detection \
#       evaluation.dataloader_num_workers=8
#
#   bash bash_scripts/regen_detection_multigpu.bash experiment_name=regen_ignore \
#       evaluation.output_dir=evaluation_outputs/regen_ignore_detection  # one node
#
#   bash bash_scripts/regen_detection_multigpu.bash revision=lora_rank64 \
#       evaluation.output_dir=evaluation_outputs/regen_lora_detection   # a registered build
#
# Naming experiment_name= is enough, and revision=<name> is enough for a build
# registered in src/edit_regen/hub/releases.py: it expands to that revision's
# experiment_name=, preset= and evaluation.target_ckpt_path=, which is how two
# ReGen versions are benchmarked against each other without retyping paths.
# `python -m src.edit_regen.hub.releases` lists what is registered. The model itself is not composed here:
# `src.edit_regen.evaluate` rebuilds every model.* section from the
# resolved_config.yaml the run saved beside its checkpoint, so the topology,
# upsample factor, LoRA shape and trainable set are the ones that were
# trained, whatever the preset defaults to. What the preset still decides is
# the data section the benchmarks are tokenized under, and that follows
# model.architecture.llm_name: regen/text_profile_ctc reads the document
# after a text profile.
# evaluation.target_ckpt_path is the run's final checkpoint,
# outputs/regen/<run>/model.pth, not the best_validation snapshot: the
# snapshot is a mid-training pick on the validation objective, and what gets
# benchmarked is the model the run ended at. Pass preset= and/or
# evaluation.target_ckpt_path= directly to use exactly what you name.
#
# Like profile_lm_generate_multigpu.bash, it takes the launcher's place: no
# torchrun, no collectives, one independent process per GPU. It shards over *tasks* rather than over one
# task's rows, because each benchmark is a separate frozen document.
#
# Slots are numbered across the whole allocation and take tasks round-robin, so
# any node/GPU count works: 8 slots (2 JURECA nodes) run one task each, 4 slots
# run two each, and a larger allocation simply leaves the surplus slots idle.
# The list is ordered longest-first so a slot that draws two tasks pairs a heavy
# benchmark with a light one.
#
# Every task writes its own `<task>_detection_metrics.json` into
# evaluation.output_dir, so the processes never contend, and one failed task is
# re-runnable on its own with REGEN_DETECTION_TASKS.

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)
cd "$REPOSITORY_ROOT"

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
PYTHON_BIN=${PYTHON_BIN:-python}

if [[ $# -eq 0 ]]; then
    echo "Usage: bash $0 {revision=<name>|experiment_name=<run>} [HYDRA OVERRIDE ...]" >&2
    exit 2
fi

# revision=<name> is the registry's shorthand; it is not a Hydra key, so it is
# replaced here by the overrides the row resolves to.
ARGV=()
for arg in "$@"; do
    case "$arg" in
        revision=*)
            REVISION_ARGS=$("$PYTHON_BIN" -m src.edit_regen.hub.releases --overrides "${arg#revision=}") || exit 2
            echo "Resolved ${arg} -> ${REVISION_ARGS}"
            # shellcheck disable=SC2206
            ARGV+=($REVISION_ARGS)
            ;;
        *) ARGV+=("$arg") ;;
    esac
done
set -- "${ARGV[@]}"

# Resolve preset= and evaluation.target_ckpt_path= from experiment_name=,
# unless the caller already named them. Only the preset is derived, from
# llm_name: the model topology is restored by the evaluator from the same
# resolved_config.yaml, so nothing about LoRA shape, trainability or the
# upsample factor has to be replayed on the command line.
declare -A LLM_NAME_TO_PRESET=(
    [text_profile_conditioned_regen_qwen3]=regen/text_profile_ctc
    [non_conditioned_regen_qwen3]=regen/ablation/unconditioned
)
HAS_PRESET=0
HAS_TARGET_CKPT=0
EXPERIMENT_NAME=
for arg in "$@"; do
    case "$arg" in
        preset=*) HAS_PRESET=1 ;;
        experiment_name=*) EXPERIMENT_NAME="${arg#experiment_name=}" ;;
        evaluation.target_ckpt_path=*) HAS_TARGET_CKPT=1 ;;
    esac
done

RESOLVED_ARGS=()
if [[ $HAS_PRESET -eq 0 ]]; then
    if [[ -z "$EXPERIMENT_NAME" ]]; then
        echo "Pass experiment_name=<run> (to auto-resolve preset=) or name preset= directly." >&2
        exit 2
    fi
    RESOLVED_CONFIG="outputs/regen/${EXPERIMENT_NAME}/resolved_config.yaml"
    if [[ ! -f "$RESOLVED_CONFIG" ]]; then
        echo "No ${RESOLVED_CONFIG}; pass preset=<preset> directly." >&2
        exit 2
    fi
    LLM_NAME=$("$PYTHON_BIN" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["model"]["architecture"]["llm_name"])' "$RESOLVED_CONFIG")
    PRESET=${LLM_NAME_TO_PRESET[$LLM_NAME]:-}
    if [[ -z "$PRESET" ]]; then
        echo "No known eval preset for llm_name=${LLM_NAME} (from ${RESOLVED_CONFIG}); pass preset=<preset> directly." >&2
        exit 2
    fi
    echo "Resolved preset=${PRESET} for experiment_name=${EXPERIMENT_NAME} (llm_name=${LLM_NAME})"
    RESOLVED_ARGS+=("preset=${PRESET}")
fi
if [[ $HAS_TARGET_CKPT -eq 0 && -n "$EXPERIMENT_NAME" ]]; then
    FINAL_CKPT="outputs/regen/${EXPERIMENT_NAME}/model.pth"
    if [[ -f "$FINAL_CKPT" ]]; then
        echo "Resolved evaluation.target_ckpt_path=${FINAL_CKPT} (the run's final checkpoint)"
        RESOLVED_ARGS+=("evaluation.target_ckpt_path=${FINAL_CKPT}")
    fi
fi
ARGS=("$@" "${RESOLVED_ARGS[@]}")

# Longest-first; override to re-run a subset, e.g.
#   REGEN_DETECTION_TASKS="privasis_zero_corpus_10k" bash $0 ...
read -r -a TASKS <<< "${REGEN_DETECTION_TASKS:-\
ai4privacy_pii_masking_300k_validation \
privasis_zero_corpus_10k \
ai4privacy_pii_masking_300k_english_validation \
spy_legal_questions \
spy_medical_consultations \
privasis_zero_hard_validation \
privasis_zero_vanilla_validation}"

# One launcher per node, as train.bash requires: two launchers sharing a node
# would hand the same GPU to two tasks and halve the throughput they were
# asked to double.
if [[ -n ${SLURM_JOB_ID:-} && -n ${SLURM_PROCID:-} ]]; then
    STEP_NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
    if [[ ${SLURM_NTASKS:-$STEP_NNODES} -ne $STEP_NNODES ]]; then
        echo "Launch with one Slurm task per node (srun --ntasks-per-node=1)." >&2
        exit 1
    fi
fi

# Address the GPUs by the identifiers the allocation actually granted, so a
# partial allocation (or an outer CUDA_VISIBLE_DEVICES) spreads over what is
# visible rather than over 0..N-1.
if [[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != NoDevFiles ]]; then
    IFS=',' read -r -a DEVICES <<< "$CUDA_VISIBLE_DEVICES"
elif [[ ${SLURM_GPUS_ON_NODE:-} =~ ^[1-9][0-9]*$ ]]; then
    mapfile -t DEVICES < <(seq 0 $((SLURM_GPUS_ON_NODE - 1)))
else
    mapfile -t DEVICES < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
if [[ ${#DEVICES[@]} -eq 0 ]]; then
    echo "No GPUs are visible to this launcher." >&2
    exit 1
fi

NODE_RANK=${SLURM_PROCID:-${SLURM_NODEID:-0}}
NODE_COUNT=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
SLOT_COUNT=$((NODE_COUNT * ${#DEVICES[@]}))

LOG_DIR=${REGEN_DETECTION_LOG_DIR:-logs/regen_detection/${SLURM_JOB_ID:-local}}
mkdir -p "$LOG_DIR"
# Per node, so a multi-node job reports its own failures and a re-run in the
# same directory does not inherit the previous attempt's list.
FAILED_FILE="${LOG_DIR}/failed-node$(printf '%02d' "${SLURM_PROCID:-${SLURM_NODEID:-0}}").txt"
rm -f "$FAILED_FILE"

echo "Node ${NODE_RANK}/${NODE_COUNT}: ${#DEVICES[@]} GPUs (${DEVICES[*]}), ${SLOT_COUNT} slots for ${#TASKS[@]} tasks"
echo "Per-task logs: ${LOG_DIR}/<task>.log"

pids=()
running=()
for local_rank in "${!DEVICES[@]}"; do
    slot=$((NODE_RANK * ${#DEVICES[@]} + local_rank))
    # This slot's share of the list, taken round-robin from its own index.
    assigned=()
    for ((index = slot; index < ${#TASKS[@]}; index += SLOT_COUNT)); do
        assigned+=("${TASKS[index]}")
    done
    if [[ ${#assigned[@]} -eq 0 ]]; then
        continue
    fi
    echo "  slot ${slot} -> GPU ${DEVICES[local_rank]}: ${assigned[*]}"
    # Sequential within the slot: one model per GPU at a time.
    (
        for task in "${assigned[@]}"; do
            CUDA_VISIBLE_DEVICES="${DEVICES[local_rank]}" \
                "$PYTHON_BIN" -m src.edit_regen.evaluate "${ARGS[@]}" \
                evaluation.phase=detection \
                "evaluation.tasks=[${task}]" \
                > "${LOG_DIR}/${task}.log" 2>&1 \
                || echo "$task" >> "$FAILED_FILE"
        done
    ) &
    pids+=($!)
    running+=("$slot")
done

for index in "${!pids[@]}"; do
    wait "${pids[index]}" || true
done

# Report every failing task rather than only the first, so one re-run covers
# all of them.
if [[ -s "$FAILED_FILE" ]]; then
    echo "Failed tasks on node ${NODE_RANK}:" >&2
    while read -r task; do
        echo "  ${task} (see ${LOG_DIR}/${task}.log)" >&2
    done < "$FAILED_FILE"
    echo "Re-run with REGEN_DETECTION_TASKS=\"$(paste -sd' ' "$FAILED_FILE")\"" >&2
    exit 1
fi
if [[ ${#running[@]} -eq 0 ]]; then
    echo "Node ${NODE_RANK}: no tasks assigned; ${#TASKS[@]} tasks over ${SLOT_COUNT} slots"
else
    echo "Node ${NODE_RANK}: slots ${running[*]} of ${SLOT_COUNT} finished"
fi
