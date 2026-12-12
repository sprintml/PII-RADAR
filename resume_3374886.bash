#!/usr/bin/env bash
set -euo pipefail

# Run from the CISPA login node. The original batch launcher must stay paused.
REPO=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
ALLOCATION_ID=3374886

if [[ ${1:-} == --worker ]]; then
    shift

    # Interface names can differ between nodes. Select each node's own route.
    route_interface=
    route_metric=
    while read -r iface destination gateway flags refcount use metric rest; do
        if [[ $destination != 00000000 || $iface == lo ||
              $iface == docker* || $iface == veth* || $iface == virbr* ||
              ! $metric =~ ^[0-9]+$ ]]; then
            continue
        fi
        if [[ -z $route_interface || $metric -lt $route_metric ]]; then
            route_interface=$iface
            route_metric=$metric
        fi
    done < /proc/net/route
    : "${route_interface:?No default-route network interface found}"

    export NCCL_SOCKET_IFNAME="$route_interface"
    export GLOO_SOCKET_IFNAME="$route_interface"
    export NCCL_IB_DISABLE=1
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_DEBUG=WARN
    export MASTER_ADDR=xe8545-a100-02
    export MASTER_PORT=34886
    export TRAIN_GPUS_PER_NODE=2

    printf '%s: interface %s, rendezvous %s:%s\n' \
        "$SLURMD_NODENAME" "$route_interface" "$MASTER_ADDR" "$MASTER_PORT"
    exec bash "$REPO/bash_scripts/train.bash" "$@"
fi

if [[ $# -eq 0 ]]; then
    printf 'Usage: bash %s preset=... experiment_name=... [training overrides...]\n' "$0" >&2
    exit 2
fi

cd "$REPO"
printf 'Using allocation %s; waiting for its resources if occupied.\n' "$ALLOCATION_ID"
printf 'Logs: %s/outputs/logs/job-%s.<step>-replacement.out\n' "$REPO" "$ALLOCATION_ID"

# No --overlap: wait inside this allocation until the current step releases
# its resources. This does not request another allocation or cancel training.
exec srun --jobid="$ALLOCATION_ID" \
    --nodes=4 --ntasks=4 --ntasks-per-node=1 --gres=gpu:2 \
    --kill-on-bad-exit=1 \
    --container-image='projects.cispa.saarland:5005#c02anko/dooooooooo:regen-v1' \
    --container-workdir="$REPO" \
    --output="$REPO/outputs/logs/job-%J-replacement.out" \
    bash "$REPO/resume_3374886.bash" --worker "$@"
