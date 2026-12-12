#!/usr/bin/env bash

# Shard the profile-LM sampling cohort across every allocated GPU.
#
#   sbatch bash_scripts/slurm_run.bash bash_scripts/eval/profile_lm_generate.bash \
#       preset=profile_lm/smollm_135m \
#       evaluation.target_ckpt_path=outputs/profile_lm/<run>/model.pth \
#       evaluation.profile_lm.num_samples=100000 \
#       evaluation.profile_lm.samples_path=outputs/evaluation/<run>/generated_profiles.arrow
#
#   bash bash_scripts/eval/profile_lm_generate.bash preset=profile_lm/smollm_135m ...   # one node
#
# This is the sampling counterpart of train.bash and takes the same place in a
# launcher invocation, but it does not run torchrun: the shards share no state
# and open no collectives. Each shard draws a contiguous slice of the cohort
# from its own seed and calibrates against the *whole* reference cohort, which
# is CPU-only -- so the shards share a calibration identity and merge with
# `GenerationMetrics.merge_states`, and one failed rank is re-runnable on its
# own by repeating its shard_index / shard_count pair.
#
# Every shard writes its own `.shard-IIofNN` metrics document, and its own
# `.shard-IIofNN` Arrow corpus when samples_path is set. Reduce the documents
# with `python -m src.edit_regen.evaluation.profile_lm merge --shards '<glob>'`;
# the corpora need no merge, since pyarrow reads the shard files as one
# dataset.

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)
cd "$REPOSITORY_ROOT"

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
PYTHON_BIN=${PYTHON_BIN:-python}

if [[ $# -eq 0 ]]; then
    echo "Usage: bash $0 preset=profile_lm/smollm_135m ...DRA OVERRIDE ...]" >&2
    exit 2
fi

# One launcher per node, as train.bash requires: two launchers sharing a node
# would hand the same GPU to two shards and halve the throughput they were
# asked to double.
if [[ -n ${SLURM_JOB_ID:-} && -n ${SLURM_PROCID:-} ]]; then
    STEP_NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
    if [[ ${SLURM_NTASKS:-$STEP_NNODES} -ne $STEP_NNODES ]]; then
        echo "Launch with one Slurm task per node (srun --ntasks-per-node=1)." >&2
        exit 1
    fi
fi

# Address the GPUs by the identifiers the allocation actually granted, so a
# partial allocation (or an outer CUDA_VISIBLE_DEVICES) shards over what is
# visible rather than over 0..N-1.
if [[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != NoDevFiles ]]; then
    IFS=',' read -r -a DEVICES <<< "$CUDA_VISIBLE_DEVICES"
elif [[ ${SLURM_GPUS_ON_NODE:-} =~ ^[1-9][0-9]*$ ]]; then
    mapfile -t DEVICES < <(seq 0 $((SLURM_GPUS_ON_NODE - 1)))
else
    mapfile -t DEVICES < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
if [[ ${#DEVICES[@]} -eq 0 ]]; then
    echo "No GPUs are visible to this launcher." >&2
    exit 1
fi

NODE_RANK=${SLURM_PROCID:-${SLURM_NODEID:-0}}
NODE_COUNT=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
SHARD_COUNT=$((NODE_COUNT * ${#DEVICES[@]}))

LOG_DIR=${PROFILE_LM_GENERATE_LOG_DIR:-outputs/logs/profile_lm_generate/${SLURM_JOB_ID:-local}}
mkdir -p "$LOG_DIR"

echo "Node ${NODE_RANK}/${NODE_COUNT}: ${#DEVICES[@]} GPUs (${DEVICES[*]}), ${SHARD_COUNT} shards total"
echo "Per-shard logs: ${LOG_DIR}/shard-*.log"

pids=()
shards=()
for local_rank in "${!DEVICES[@]}"; do
    shard=$((NODE_RANK * ${#DEVICES[@]} + local_rank))
    log="${LOG_DIR}/shard-$(printf '%02d' "$shard").log"
    CUDA_VISIBLE_DEVICES="${DEVICES[local_rank]}" \
        "$PYTHON_BIN" -m src.edit_regen.evaluate "$@" \
        "evaluation.profile_lm.shard_index=${shard}" \
        "evaluation.profile_lm.shard_count=${SHARD_COUNT}" \
        > "$log" 2>&1 &
    pids+=($!)
    shards+=("$shard")
done

# Report every failing shard rather than only the first, so one re-run covers
# all of them.
status=0
for index in "${!pids[@]}"; do
    if ! wait "${pids[index]}"; then
        echo "Shard ${shards[index]} of ${SHARD_COUNT} failed; see ${LOG_DIR}/shard-$(printf '%02d' "${shards[index]}").log" >&2
        status=1
    fi
done
if [[ $status -eq 0 ]]; then
    echo "Node ${NODE_RANK}: shards ${shards[*]} of ${SHARD_COUNT} finished"
fi
exit "$status"
