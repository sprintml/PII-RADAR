#!/usr/bin/env bash

set -euo pipefail

NPROC_PER_NODE=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
# Multi-node settings from SLURM.
NNODES=${SLURM_NNODES:-1}
NODE_RANK=${SLURM_NODEID:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 2000-65000 -n 1)}

echo "Node Rank: $NODE_RANK / $NNODES"
echo "Master: ${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT}"
echo "GPUs per node: $NPROC_PER_NODE"
echo "Config overrides: $*"

export WANDB_PROJECT=edit_regen
export TOKENIZERS_PARALLELISM=true

# The shell owns distributed launch details; Hydra owns experiment settings.
uv run --frozen torchrun --nproc_per_node "$NPROC_PER_NODE" \
    --nnodes "$NNODES" \
    --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    --module src.edit_regen.finetune \
    "$@"
