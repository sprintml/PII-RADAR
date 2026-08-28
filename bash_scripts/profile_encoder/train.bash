#!/usr/bin/env bash

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)
cd "$REPOSITORY_ROOT"

export WANDB_PROJECT=${WANDB_PROJECT:-edit_regen}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
SRUN_BIN=${SRUN_BIN:-srun}
SCONTROL_BIN=${SCONTROL_BIN:-scontrol}

# These defaults launch the full-data experiment requested for pretrained
# ModernBERT and fresh decoder LoRA. Additional command-line overrides are
# appended, so a caller can replace any value without editing this script.
HYDRA_OVERRIDES=(
    stack=profile_reconstruction_modernbert
    decoder_lora=rank8
    profile_encoder.decoder_is_causal=false
    dataset.num_samples=null
    recipe.max_steps=-1
    recipe.num_train_epochs=10
    recipe.global_train_batch_size=1024
    recipe.per_device_train_batch_size=32
    recipe.save_strategy=steps
    recipe.save_steps=2500
    recipe.save_total_limit=1
    experiment_name=modernbert_pretrained_qwen_bidi_lora_full_10ep
    "$@"
)

gpu_count() {
    if [[ -n ${PROFILE_ENCODER_GPUS_PER_NODE:-} ]]; then
        printf '%s\n' "$PROFILE_ENCODER_GPUS_PER_NODE"
        return
    fi
    if [[ ${SLURM_GPUS_ON_NODE:-} =~ ^[0-9]+$ ]]; then
        printf '%s\n' "$SLURM_GPUS_ON_NODE"
        return
    fi
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != NoDevFiles ]]; then
        local devices=${CUDA_VISIBLE_DEVICES//,/ }
        # shellcheck disable=SC2086
        set -- $devices
        printf '%s\n' "$#"
        return
    fi
    nvidia-smi --query-gpu=index --format=csv,noheader | wc -l
}

slurm_master_address() {
    if [[ -n ${MASTER_ADDR:-} ]]; then
        printf '%s\n' "$MASTER_ADDR"
        return
    fi
    local node_list=${SLURM_STEP_NODELIST:-${SLURM_JOB_NODELIST:-}}
    if [[ -z $node_list ]]; then
        printf '127.0.0.1\n'
        return
    fi
    if command -v "$SCONTROL_BIN" >/dev/null 2>&1; then
        local nodes=()
        mapfile -t nodes < <("$SCONTROL_BIN" show hostnames "$node_list")
        if [[ ${#nodes[@]} -gt 0 ]]; then
            printf '%s\n' "${nodes[0]}"
            return
        fi
    fi

    # Container images commonly omit Slurm client binaries. Handle the usual
    # compact host-list forms without them, including the CISPA form
    # `xe8545-a100-[18,20]` and standard forms such as `node[001-004]`.
    local prefix range_list first suffix
    if [[ $node_list == *"["* && $node_list == *"]"* ]]; then
        prefix=${node_list%%\[*}
        range_list=${node_list#*\[}
        range_list=${range_list%%\]*}
        first=${range_list%%,*}
        first=${first%%-*}
        suffix=${node_list#*\]}
        suffix=${suffix%%,*}
        printf '%s%s%s\n' "$prefix" "$first" "$suffix"
        return
    fi
    printf '%s\n' "${node_list%%,*}"
}

slurm_master_port() {
    if [[ -n ${MASTER_PORT:-} ]]; then
        printf '%s\n' "$MASTER_PORT"
        return
    fi
    # Every node derives the same unprivileged port. A caller can set
    # MASTER_PORT explicitly when running multiple trainers in one allocation.
    local job_id=${SLURM_JOB_ID:-0}
    job_id=${job_id%%_*}
    if [[ ! $job_id =~ ^[0-9]+$ ]]; then
        echo "Cannot derive MASTER_PORT from SLURM_JOB_ID=$job_id" >&2
        exit 1
    fi
    printf '%s\n' "$((10000 + job_id % 50000))"
}

launch_torchrun() {
    local nnodes=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
    local node_rank=${SLURM_NODEID:-0}
    local nproc_per_node
    nproc_per_node=$(gpu_count)
    if [[ ! $nproc_per_node =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid GPUs-per-node value: $nproc_per_node" >&2
        exit 1
    fi

    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        local master_addr master_port
        master_addr=$(slurm_master_address)
        master_port=$(slurm_master_port)
        echo "Slurm job ${SLURM_JOB_ID}: node rank ${node_rank}/${nnodes}, ${nproc_per_node} GPUs"
        echo "Distributed rendezvous: ${master_addr}:${master_port}"
        exec "$TORCHRUN_BIN" \
            --nnodes "$nnodes" \
            --nproc_per_node "$nproc_per_node" \
            --node_rank "$node_rank" \
            --master_addr "$master_addr" \
            --master_port "$master_port" \
            --module src.edit_regen.finetune \
            "${HYDRA_OVERRIDES[@]}"
    fi

    echo "Non-Slurm launch: one node, ${nproc_per_node} GPUs"
    exec "$TORCHRUN_BIN" \
        --standalone \
        --nnodes 1 \
        --nproc_per_node "$nproc_per_node" \
        --module src.edit_regen.finetune \
        "${HYDRA_OVERRIDES[@]}"
}

if [[ -n ${SLURM_JOB_ID:-} && -z ${PROFILE_ENCODER_SLURM_WORKER:-} && -z ${SLURM_PROCID:-} ]]; then
    # An sbatch script runs once on the batch host. Fan out exactly one launcher
    # per allocated node; each launcher then starts one worker per visible GPU.
    NNODES=${SLURM_NNODES:-1}
    MASTER_ADDR=$(slurm_master_address)
    MASTER_PORT=$(slurm_master_port)
    export MASTER_ADDR MASTER_PORT
    echo "Starting ${NNODES} Slurm node launchers via ${MASTER_ADDR}:${MASTER_PORT}"
    exec "$SRUN_BIN" \
        --nodes "$NNODES" \
        --ntasks "$NNODES" \
        --ntasks-per-node 1 \
        --kill-on-bad-exit=1 \
        env PROFILE_ENCODER_SLURM_WORKER=1 \
        bash "$SCRIPT_PATH" \
        "$@"
fi

# When the caller invokes this script through srun directly, require exactly
# one launcher per node. Multiple launchers on one node would contend for the
# same visible GPUs.
if [[ -n ${SLURM_JOB_ID:-} && -n ${SLURM_PROCID:-} ]]; then
    STEP_NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
    if [[ ${SLURM_NTASKS:-$STEP_NNODES} -ne $STEP_NNODES || ${SLURM_LOCALID:-0} -ne 0 ]]; then
        echo "Launch with one Slurm task per node (srun --ntasks-per-node=1)." >&2
        exit 1
    fi
fi

launch_torchrun
