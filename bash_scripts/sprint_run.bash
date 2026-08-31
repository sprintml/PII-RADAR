#!/usr/bin/env bash

#SBATCH --partition=all
#SBATCH --job-name=regen
#SBATCH --output=slurm-%j.out

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: sbatch --gres=gpu:X $0 SCRIPT [ARG ...]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Running the wrapper from an existing `srun --pty bash` allocation should not
# create a nested Slurm step that competes for the same GPUs.
if [[ -n ${SLURM_PROCID:-} ]]; then
    exec bash "$@"
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "No Slurm allocation detected; running the command directly." >&2
    exec bash "$@"
fi

NNODES=${SLURM_NNODES:-1}

if [[ -z ${MASTER_ADDR:-} ]]; then
    mapfile -t SLURM_HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
    if [[ ${#SLURM_HOSTS[@]} -eq 0 ]]; then
        echo "Could not resolve a rendezvous host from ${SLURM_JOB_NODELIST}" >&2
        exit 1
    fi
    MASTER_ADDR=${SLURM_HOSTS[0]}
fi
MASTER_PORT=${MASTER_PORT:-$((10000 + SLURM_JOB_ID % 50000))}
export MASTER_ADDR MASTER_PORT

echo "Launching on ${NNODES} node(s); rendezvous ${MASTER_ADDR}:${MASTER_PORT}"

# Start one torchrun launcher per node. The invoked training script determines
# the number of local workers from the GPUs visible in that Slurm task.
exec srun \
    --nodes="$NNODES" \
    --ntasks="$NNODES" \
    --ntasks-per-node=1 \
    --kill-on-bad-exit=1 \
    bash "$@"
