#!/usr/bin/env bash
# Train one target / reference LLM of the leakage experiments (Sec. 3, Appx. D):
# the entry <config>_ref of config/leakage/models/<method>.yaml on the stories of
# reference split half <reference_idx>, with the recipe of the configs' defaults
# (constant lr 1e-5, effective batch 64, bf16, seed 2137).
#
#   bash bash_scripts/leakage/training/train.bash <method> <config> <reference_idx> [finetune args...]
#
#   bash bash_scripts/leakage/training/train.bash long_stories_short olmo_long_stories_presidio 0
#   EPOCHS=20 SAVE_EPOCHS=10,15 bash bash_scripts/leakage/training/train.bash \
#       long_stories_short olmo_long_stories_presidio 0
#
# <config> is given without the trailing "_ref" (as the source's train_ref.bash).
# Extra arguments go to src.edit_regen.leakage.training.finetune after the
# defaults, so they override them. Environment:
#   EPOCHS             epochs; 1 for InfoRMIA (default), 20 for 1B greedy extraction
#   SAVE_EPOCHS        comma-separated epochs that also write epoch_<k>/ checkpoints
#   LOCAL_BATCH_SIZE   micro-batch per GPU (default 4)
#   GLOBAL_BATCH_SIZE  effective batch (default 64); the accumulation is derived
#   DEEPSPEED          DeepSpeed config (default config/leakage/deepspeed_stage2_constant.json,
#                      as the paper's runs); "none" trains with plain DDP instead
#   OUTP_DIR           output directory (default: see common.bash)
#   TORCHRUN_BIN, PYTHON_BIN, TRAIN_GPUS_PER_NODE
#
# Run on a GPU node: under Slurm through bash_scripts/slurm_run.bash,
# which start one launcher per node (see submit.bash for array jobs).

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
TRAINING_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$TRAINING_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$TRAINING_DIR/common.bash"

if [[ $# -lt 3 ]]; then
    sed -n '2,30p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
    exit 2
fi
METHOD=$1
CONFIG=$2
REFERENCE_IDX=$3
shift 3

EPOCHS=${EPOCHS:-1}
SAVE_EPOCHS=${SAVE_EPOCHS:-}
LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-4}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
DEEPSPEED=${DEEPSPEED:-config/leakage/deepspeed_stage2_constant.json}
OUTP_DIR=${OUTP_DIR:-$(leakage_output_dir "$METHOD" "$CONFIG" "$REFERENCE_IDX" "$EPOCHS")}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
PYTHON_BIN=${PYTHON_BIN:-python}

gpu_count() {
    if [[ -n ${TRAIN_GPUS_PER_NODE:-} ]]; then
        printf '%s\n' "$TRAIN_GPUS_PER_NODE"
        return
    fi
    if [[ ${SLURM_GPUS_ON_NODE:-} =~ ^[0-9]+$ ]]; then
        printf '%s\n' "$SLURM_GPUS_ON_NODE"
        return
    fi
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES, so count from it when it is set.
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != NoDevFiles ]]; then
        local devices=${CUDA_VISIBLE_DEVICES//,/ }
        # shellcheck disable=SC2086
        set -- $devices
        printf '%s\n' "$#"
        return
    fi
    nvidia-smi --query-gpu=index --format=csv,noheader | wc -l
}

NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
NODE_RANK=${SLURM_NODEID:-0}
NPROC_PER_NODE=$(gpu_count)
if [[ ! $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid GPUs-per-node value: $NPROC_PER_NODE" >&2
    exit 1
fi
TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))
if (( GLOBAL_BATCH_SIZE % (LOCAL_BATCH_SIZE * TOTAL_GPUS) != 0 )); then
    echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE is not a multiple of" \
        "LOCAL_BATCH_SIZE=$LOCAL_BATCH_SIZE x $TOTAL_GPUS GPUs" >&2
    exit 1
fi
GRADIENT_ACCUMULATION_STEPS=$((GLOBAL_BATCH_SIZE / (LOCAL_BATCH_SIZE * TOTAL_GPUS)))

OPTIONAL_ARGS=()
if [[ $DEEPSPEED != none ]]; then
    if ! "$PYTHON_BIN" -c 'import deepspeed' >/dev/null 2>&1; then
        echo "DeepSpeed is not installed in this environment. Install it, or set" \
            "DEEPSPEED=none to train with plain DDP (fine for the 1B models;" \
            "the 7B full fine-tune needs ZeRO-2's sharded optimizer state)." >&2
        exit 1
    fi
    OPTIONAL_ARGS+=(--deepspeed "$DEEPSPEED")
fi
if [[ -n $SAVE_EPOCHS ]]; then
    OPTIONAL_ARGS+=(--save_full_model_at_epochs "$SAVE_EPOCHS")
fi

export WANDB_PROJECT=${WANDB_PROJECT:-leakage}
# wandb writes its run directories to $WANDB_DIR/wandb, so this puts them in outputs/wandb.
export WANDB_DIR=${WANDB_DIR:-$REPOSITORY_ROOT/outputs}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}
# Gated base models (google/gemma-3-1b-pt) read the token from a repo-root
# HF file when the environment does not provide one.
if [[ -z ${HF_TOKEN:-} && -f HF ]]; then
    HF_TOKEN=$(tr -d '[:space:]' < HF)
    export HF_TOKEN
fi

echo "Method: $METHOD, Config: ${CONFIG}_ref, Reference Index: $REFERENCE_IDX"
echo "Epochs: $EPOCHS${SAVE_EPOCHS:+ (epoch checkpoints: $SAVE_EPOCHS)}, Output: $OUTP_DIR"
echo "Node Rank: $NODE_RANK / $NNODES, GPUs per node: $NPROC_PER_NODE"
echo "Micro-batch: $LOCAL_BATCH_SIZE, Accumulation: $GRADIENT_ACCUMULATION_STEPS," \
    "Effective batch: $GLOBAL_BATCH_SIZE, DeepSpeed: $DEEPSPEED"
echo "Extra args: ${*:-<none>}"

if [[ $NNODES -eq 1 ]]; then
    RENDEZVOUS=(--standalone --nnodes 1)
else
    : "${MASTER_ADDR:?multi-node runs need MASTER_ADDR (set by bash_scripts/*_run.bash)}"
    : "${MASTER_PORT:?multi-node runs need MASTER_PORT (set by bash_scripts/*_run.bash)}"
    RENDEZVOUS=(--nnodes "$NNODES" --node_rank "$NODE_RANK"
        --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
fi

exec "$TORCHRUN_BIN" "${RENDEZVOUS[@]}" \
    --nproc_per_node "$NPROC_PER_NODE" \
    --module src.edit_regen.leakage.training.finetune \
    --method "$METHOD" \
    --config "${CONFIG}_ref" \
    --reference_idx "$REFERENCE_IDX" \
    --output_dir "$OUTP_DIR" \
    --num_train_epochs "$EPOCHS" \
    --per_device_train_batch_size "$LOCAL_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    "${OPTIONAL_ARGS[@]}" \
    "$@"
