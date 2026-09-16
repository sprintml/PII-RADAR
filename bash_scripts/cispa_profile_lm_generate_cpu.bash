#!/usr/bin/env bash

# Shard the profile-LM sampling cohort across CPU-only Slurm array tasks.
#
#   sbatch --array=0-7 --cpus-per-task=32 --gres=NONE --partition=wdr,r65257773x \
#       --export=ALL,SHARD_COUNT=8,NVIDIA_VISIBLE_DEVICES=void \
#       bash_scripts/cispa_run.bash \
#       <abs>/bash_scripts/cispa_profile_lm_generate_cpu.bash preset=profile_lm/smollm_135m ...
#
# The GPU launcher derives its shards from the visible devices; here one array
# task is one shard, so Slurm does the fan-out and a failed task re-runs alone
# with `--array=<n>`. Threads are pinned to the task's own cpus-per-task:
# SmolLM-135M generates one token per step, and those matmuls are too small to
# feed more than ~32-64 threads -- measured, 128 threads is *slower* than 64 --
# so several narrow tasks beat one wide one.
#
# `NVIDIA_VISIBLE_DEVICES=void` is required: the container's enroot nvidia hook
# aborts on a node with no GPU driver, which every CPU partition node is.

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=1

THREADS=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"

SHARD_INDEX=${SLURM_ARRAY_TASK_ID:-0}
SHARD_COUNT=${SHARD_COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}

echo "shard ${SHARD_INDEX}/${SHARD_COUNT} on $(hostname), ${THREADS} threads"

exec /opt/venv/bin/python -m src.edit_regen.evaluate "$@" \
    "evaluation.profile_lm.shard_index=${SHARD_INDEX}" \
    "evaluation.profile_lm.shard_count=${SHARD_COUNT}"
