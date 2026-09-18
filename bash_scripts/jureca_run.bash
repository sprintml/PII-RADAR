#!/usr/bin/env bash

# JURECA launcher adapted from:
# /storage1/antoni/multimodal_memorization/bash_scripts/judec_run.bash
#
# Usage:
#   sbatch bash_scripts/jureca_run.bash bash_scripts/train.bash preset=regen/text_profile_ctc [args...]

#SBATCH --account=hai_1368
#SBATCH --partition=dc-hwai
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=1-00:00:00
#SBATCH --output=../logs/%j.out
#SBATCH --job-name=GUROMPL

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: sbatch $0 SCRIPT [ARG ...]" >&2
    exit 2
fi

SCRIPT=$1
shift

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Catch SIGTERM from scancel so the launcher exits cleanly.
trap 'echo "Caught SIGTERM, exiting..."; exit 0' SIGTERM

# Propagate the allocated CPU count to each srun task.
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-48}"

module load uv
module load Stages/2025
module load CUDA/12
source .venv/bin/activate
echo "Using Python from: $(which python)"

export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
if [[ ${SYSTEMNAME:-} == juwelsbooster || ${SYSTEMNAME:-} == juwels || \
      ${SYSTEMNAME:-} == jurecadc || ${SYSTEMNAME:-} == jusuf ]]; then
    MASTER_ADDR="${MASTER_ADDR}i"
fi
export MASTER_ADDR

# JURECA's InfiniBand interface is required for multi-node collectives.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ib0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ib0}"
export MASTER_PORT="${MASTER_PORT:-$(shuf -i 2000-65000 -n 1)}"

export HF_HUB_OFFLINE=1
# Keep W&B enabled locally while preventing any compute-node upload. An
# inherited WANDB_DISABLED would suppress the local run files entirely.
unset WANDB_DISABLED
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_DIR:-$PWD/wandb}"
mkdir -p "$WANDB_DIR"

jutil env activate -p hai_1179

exec srun bash "$SCRIPT" "$@"
