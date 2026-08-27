#!/usr/bin/env bash
#SBATCH --job-name=regen-eval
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
export TOKENIZERS_PARALLELISM=false

mapfile -t CONFIG_OVERRIDES <<< "${REGEN_CONFIG_OVERRIDES:-dataset/privasis_synthetic=smoke}"
COMMON=(
    "${CONFIG_OVERRIDES[@]}"
    evaluation.output_dir=evaluation_outputs/smoke
    evaluation.num_samples=16
    evaluation.batch_size=16
    evaluation.dataloader_num_workers=1
    evaluation.seed=42
)

uv run --frozen python -m src.edit_regen.evaluate "${COMMON[@]}"

for task in \
    privasis_zero_vanilla_validation \
    privasis_zero_vanilla_test \
    privasis_zero_hard_validation \
    privasis_zero_hard_test \
    privasis_zero_corpus_10k
do
    uv run --frozen python -m src.edit_regen.evaluate \
        "${COMMON[@]}" \
        "evaluation.dataset_task=$task"
done
