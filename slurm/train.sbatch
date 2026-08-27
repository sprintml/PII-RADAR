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
export OUTP_DIR=models/smoke/regen_naive/regen_qwen3_0.6B
export REGEN_NUM_SAMPLES=512

bash bash_scripts/regen/train.bash regen_naive regen_qwen3_0.6B
