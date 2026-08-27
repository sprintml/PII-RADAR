#!/usr/bin/env bash
#SBATCH --job-name=regen-cache
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=sprint4
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail
cd /storage1/antoni/regen_train
unset VIRTUAL_ENV
export TOKENIZERS_PARALLELISM=false

mapfile -t CONFIG_OVERRIDES <<< "${REGEN_CONFIG_OVERRIDES:-dataset/privasis_synthetic=smoke}"
uv run --frozen python -m src.edit_regen.data.precompute_synthetic_pii \
    "${CONFIG_OVERRIDES[@]}" \
    precompute.workers=8 \
    precompute.force=true
