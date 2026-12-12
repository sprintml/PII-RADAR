#!/usr/bin/env bash

#SBATCH --gres=gpu:4
#SBATCH --partition=tmp,xe8545,gpu
#SBATCH --output=logs/job-%j.out
#SBATCH --job-name=GUROMPL
#SBATCH --time=5-00:00:00

# regen-v2 = regen-v1 plus the leakage extra (deepspeed, pandas) and nvcc 12.6; IMAGE=... overrides.
IMAGE=${IMAGE:-projects.cispa.saarland:5005#c02anko/dooooooooo:regen-v2}

set -euo pipefail

# Select the routable host interface instead of assuming one interface name
# across all CISPA GPU partitions. /proc/net/route is available on the host
# even when the training container does not include the `ip` command.
detect_default_route_interface() {
    awk '
        NR > 1 && $2 == "00000000" &&
        $1 != "lo" && $1 !~ /^docker/ && $1 !~ /^veth/ && $1 !~ /^virbr/ {
            metric = $7 + 0
            if (!found || metric < best_metric) {
                interface = $1
                best_metric = metric
                found = 1
            }
        }
        END {
            if (found) {
                print interface
            }
        }
    ' /proc/net/route
}

if [[ -z ${NCCL_SOCKET_IFNAME:-} ]]; then
    NCCL_SOCKET_IFNAME=$(detect_default_route_interface)
    if [[ -z $NCCL_SOCKET_IFNAME ]]; then
        echo "Could not detect a routable NCCL interface from /proc/net/route." >&2
        echo "Set NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME explicitly." >&2
        exit 1
    fi
fi
export NCCL_SOCKET_IFNAME

# Gloo requires one concrete interface name. Its automatic default should be
# the same route-selected interface, even if a caller gives NCCL a prefix list.
if [[ -z ${GLOO_SOCKET_IFNAME:-} ]]; then
    GLOO_SOCKET_IFNAME=$(detect_default_route_interface)
    if [[ -z $GLOO_SOCKET_IFNAME ]]; then
        echo "Could not detect a routable Gloo interface from /proc/net/route." >&2
        echo "Set GLOO_SOCKET_IFNAME explicitly." >&2
        exit 1
    fi
fi
export GLOO_SOCKET_IFNAME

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
