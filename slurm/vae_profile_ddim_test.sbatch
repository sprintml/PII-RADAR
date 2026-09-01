#!/usr/bin/env bash
#SBATCH --job-name=vae-ddim-test
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --nodelist=sprint4
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

readonly PROJECT_ROOT=/storage1/antoni/regen_train
readonly PYTHON_BIN=${PROJECT_ROOT}/.venv/bin/python

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "VAE profile DDIM tests may run only inside a Slurm job" >&2
    exit 2
fi
if [[ -z ${SLURM_PROCID:-} ]]; then
    exec srun \
        --nodes=1 \
        --ntasks=1 \
        --gres=gpu:1 \
        --kill-on-bad-exit=1 \
        bash "$0"
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} || ${CUDA_VISIBLE_DEVICES} == NoDevFiles ]]; then
    echo "Slurm did not expose a CUDA device" >&2
    exit 2
fi

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "${PROJECT_ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
"${PYTHON_BIN}" -c 'import torch; print("SLURM_CUDA", torch.cuda.is_available(), torch.cuda.device_count(), torch.version.cuda)'
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
"${PYTHON_BIN}" -m pytest -q
exec "${PYTHON_BIN}" -m slurm.vae_profile_ddim_preflight
