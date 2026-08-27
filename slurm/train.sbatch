#!/usr/bin/env bash
#SBATCH --job-name=regen-train
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nodelist=sprint4
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail
cd /storage1/antoni/regen_train
unset VIRTUAL_ENV
export WANDB_MODE=offline

mapfile -t CONFIG_OVERRIDES <<< "${REGEN_CONFIG_OVERRIDES:-dataset/privasis_synthetic=smoke}"
bash bash_scripts/regen/train.bash "${CONFIG_OVERRIDES[@]}"
