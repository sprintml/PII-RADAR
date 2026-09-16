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
# Naming experiment_name= is enough: the preset a run trained under is a
# Hydra composition, not a field the run's own resolved_config.yaml records,
# but every preset derived from regen/base (detection, ignore,
# replacement_warmup, init_warmed_up, ...) shares regen/base's
# model.architecture.llm_name, and each standalone preset (naive_ctc,
# text_profile_ctc) has its own -- so llm_name alone picks the right eval
# preset. model.trainable.components and model.lora.{rank,alpha} are read as
# leaf values from the same resolved_config.yaml, not reselected by group
# name, because an ablation run (a full-fine-tune variant, a different LoRA
# rank, ...) can override those fields on top of a preset's default group,
# and the checkpoint's decoder_state or LoRA shapes must then match what
# gets built, not what the named group alone would produce.
# evaluation.target_ckpt_path prefers the run's best_validation checkpoint
# when one was written. Pass preset=, model.trainable.components=,
# model.lora.rank=/model.lora.alpha= and/or evaluation.target_ckpt_path=
# directly to skip any of this and use exactly what you name.
#
# This is the detection counterpart of ddim_generate_multigpu.bash and takes
# the same place in a launcher invocation: no torchrun, no collectives, one
# independent process per GPU. It shards over *tasks* rather than over one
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
    echo "Usage: bash $0 experiment_name=<run> [HYDRA OVERRIDE ...]" >&2
    exit 2
fi

# Resolve preset=, model.trainable.components=, model.lora.{rank,alpha}=
# and evaluation.target_ckpt_path= from experiment_name=, unless the caller
# already named them. llm_name alone picks the eval preset (see the header
# comment); components/rank/alpha are pinned as leaf values, not by
# reselecting a named model/trainable or model/lora group, because an
# ablation run can override those fields on top of a group's default (a
# lora/rank8 group whose rank was itself overridden to 64 at train time, for
# instance) and the group name alone would silently rebuild the wrong
# topology. dropout and targets are fixed elsewhere in the codebase
# (DecoderLoRAConfig.validate), so they need no override.
declare -A LLM_NAME_TO_PRESET=(
    [profile_conditioned_regen_qwen3]=regen/base
    [non_conditioned_regen_qwen3]=regen/naive_ctc
    [text_profile_conditioned_regen_qwen3]=regen/text_profile_ctc
)
HAS_PRESET=0
HAS_TARGET_CKPT=0
HAS_TRAINABLE=0
HAS_LORA=0
EXPERIMENT_NAME=
for arg in "$@"; do
    case "$arg" in
        preset=*) HAS_PRESET=1 ;;
        experiment_name=*) EXPERIMENT_NAME="${arg#experiment_name=}" ;;
        evaluation.target_ckpt_path=*) HAS_TARGET_CKPT=1 ;;
        model/trainable=*|model.trainable.*) HAS_TRAINABLE=1 ;;
        model/lora=*|model.lora.*) HAS_LORA=1 ;;
    esac
done

RESOLVED_ARGS=()
if [[ $HAS_PRESET -eq 0 || $HAS_TRAINABLE -eq 0 || $HAS_LORA -eq 0 ]]; then
    if [[ -z "$EXPERIMENT_NAME" ]]; then
        echo "Pass experiment_name=<run> (to auto-resolve preset=/model.trainable.components=/model.lora.rank=,alpha=) or name them directly." >&2
        exit 2
    fi
    RESOLVED_CONFIG="outputs/regen/${EXPERIMENT_NAME}/resolved_config.yaml"
    if [[ ! -f "$RESOLVED_CONFIG" ]]; then
        echo "No ${RESOLVED_CONFIG}; pass preset=<preset> directly." >&2
        exit 2
    fi
    read -r LLM_NAME LORA_RANK LORA_ALPHA TRAINABLE_COMPONENTS <<<"$("$PYTHON_BIN" - "$RESOLVED_CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as handle:
    config = yaml.safe_load(handle)
architecture = config["model"]["architecture"]
lora = config["model"]["lora"]
trainable = config["model"]["trainable"]
print(
    architecture["llm_name"],
    lora["rank"],
    lora["alpha"],
    ",".join(trainable["components"]),
)
PY
    )"
    if [[ $HAS_PRESET -eq 0 ]]; then
        PRESET=${LLM_NAME_TO_PRESET[$LLM_NAME]:-}
        if [[ -z "$PRESET" ]]; then
            echo "No known eval preset for llm_name=${LLM_NAME} (from ${RESOLVED_CONFIG}); pass preset=<preset> directly." >&2
            exit 2
        fi
        echo "Resolved preset=${PRESET} for experiment_name=${EXPERIMENT_NAME} (llm_name=${LLM_NAME})"
        RESOLVED_ARGS+=("preset=${PRESET}")
    fi
    if [[ $HAS_LORA -eq 0 ]]; then
        echo "Resolved model.lora.rank=${LORA_RANK} model.lora.alpha=${LORA_ALPHA} for experiment_name=${EXPERIMENT_NAME}"
        RESOLVED_ARGS+=("model.lora.rank=${LORA_RANK}" "model.lora.alpha=${LORA_ALPHA}")
    fi
    if [[ $HAS_TRAINABLE -eq 0 ]]; then
        echo "Resolved model.trainable.components=[${TRAINABLE_COMPONENTS}] for experiment_name=${EXPERIMENT_NAME}"
        RESOLVED_ARGS+=("model.trainable.components=[${TRAINABLE_COMPONENTS}]")
    fi
fi
if [[ $HAS_TARGET_CKPT -eq 0 && -n "$EXPERIMENT_NAME" ]]; then
    BEST_CKPT="outputs/regen/${EXPERIMENT_NAME}/best_validation/model.pth"
    if [[ -f "$BEST_CKPT" ]]; then
        echo "Resolved evaluation.target_ckpt_path=${BEST_CKPT} (best_validation over the final checkpoint)"
        RESOLVED_ARGS+=("evaluation.target_ckpt_path=${BEST_CKPT}")
    fi
fi
ARGS=("$@" "${RESOLVED_ARGS[@]}")

# Longest-first; override to re-run a subset, e.g.
#   REGEN_DETECTION_TASKS="privasis_zero_corpus_10k" bash $0 ...
read -r -a TASKS <<< "${REGEN_DETECTION_TASKS:-\
ai4privacy_pii_masking_300k_validation \
privasis_zero_corpus_10k \
ai4privacy_english_10k_holdout \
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
