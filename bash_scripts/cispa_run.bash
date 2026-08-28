#!/usr/bin/env bash

#SBATCH --gres=gpu:4
#SBATCH --partition=tmp,xe8545,gpu
#SBATCH --output=logs/job-%j.out
#SBATCH --job-name=GUROMPL
#SBATCH --time=5-00:00:00

IMAGE=projects.cispa.saarland:5005#c02anko/dooooooooo:regen-v1

set -euo pipefail

# Pyxis creates container-local veth interfaces which NCCL may otherwise pick
# for inter-node traffic.  The CISPA GPU nodes communicate over eno12399.
# Keep these as defaults so callers can override them for another partition.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno12399}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME}}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Resolve the distributed rendezvous before entering the Pyxis container.
# Slurm client programs such as `scontrol` are available on the batch host but
# are intentionally absent from the training image. srun exports these values
# to every container task.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    if [[ -z ${MASTER_ADDR:-} ]]; then
        mapfile -t SLURM_HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
        if [[ ${#SLURM_HOSTS[@]} -eq 0 ]]; then
            echo "Could not resolve MASTER_ADDR from ${SLURM_JOB_NODELIST}" >&2
            exit 1
        fi
        MASTER_ADDR=${SLURM_HOSTS[0]}
    fi
    if [[ -z ${MASTER_PORT:-} ]]; then
        MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))
    fi
    export MASTER_ADDR MASTER_PORT
    echo "Distributed rendezvous: ${MASTER_ADDR}:${MASTER_PORT}"
    echo "Distributed interface: ${NCCL_SOCKET_IFNAME} (NCCL IB disabled: ${NCCL_IB_DISABLE})"
fi

srun test -f ~/CISPA-home/.config/enroot/.credentials

exec srun --container-image="$IMAGE" bash "$@"
