#!/usr/bin/env bash
#SBATCH --job-name=regen-preflight
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --nodelist=sprint4
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail
cd /storage1/antoni/regen_train
unset VIRTUAL_ENV
export TOKENIZERS_PARALLELISM=false

uv run --frozen python -m slurm.preflight
