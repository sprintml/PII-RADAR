#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <method_name> <config_name>"
    exit 1
fi

METHOD_NAME=$1
CONFIG_NAME=$2

NPROC_PER_NODE=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
# Multi-node settings from SLURM.
NNODES=${SLURM_NNODES:-1}
NODE_RANK=${SLURM_NODEID:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 2000-65000 -n 1)}
TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))

LOCAL_BATCH_SIZE=32
GRADIENT_ACCUMULATION_STEPS=$((128 / (LOCAL_BATCH_SIZE * TOTAL_GPUS)))
if [ "$GRADIENT_ACCUMULATION_STEPS" -lt 1 ]; then
    GRADIENT_ACCUMULATION_STEPS=1
fi

echo "Node Rank: $NODE_RANK / $NNODES"
echo "Master: ${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT}"
echo "GPUs per node: $NPROC_PER_NODE, Total GPUs: $TOTAL_GPUS"
echo "GPU Batch Size: $LOCAL_BATCH_SIZE"
echo "Gradient Accumulation Steps: $GRADIENT_ACCUMULATION_STEPS"
echo "Method: $METHOD_NAME, Config: $CONFIG_NAME"

export WANDB_PROJECT=edit_regen
export OUTP_DIR=${OUTP_DIR:-models/${METHOD_NAME}/${CONFIG_NAME}}
export TOKENIZERS_PARALLELISM=true

EXTRA_ARGS=()
if [ -n "${REGEN_NUM_SAMPLES:-}" ]; then
    EXTRA_ARGS+=(--num_samples "$REGEN_NUM_SAMPLES")
fi

# Training hyperparameters are supplied by config/models/${METHOD_NAME}.yaml.
uv run --frozen torchrun --nproc_per_node "$NPROC_PER_NODE" \
    --nnodes "$NNODES" \
    --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    --module src.edit_regen.finetune \
    --config "$CONFIG_NAME" \
    --method "$METHOD_NAME" \
    --output_dir "$OUTP_DIR" \
    --ddp_find_unused_parameters False \
    --save_strategy "no" \
    --dataloader_num_workers 4 \
    --logging_steps 1 \
    --gradient_checkpointing True \
    --bf16 True \
    --fp16 False \
    --dataloader_persistent_workers True \
    --report_to wandb \
    --per_device_train_batch_size $LOCAL_BATCH_SIZE \
    --per_device_eval_batch_size $LOCAL_BATCH_SIZE \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --seed 2137 \
    "${EXTRA_ARGS[@]}"
