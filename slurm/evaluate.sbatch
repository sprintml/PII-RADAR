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

CHECKPOINT=models/smoke/regen_naive/regen_qwen3_0.6B/regen_state.pt
OUTPUT_DIR=evaluation_outputs/smoke
COMMON=(
    --method regen_naive
    --model_name regen_qwen3_0.6B
    --target_ckpt_path "$CHECKPOINT"
    --output_dir "$OUTPUT_DIR"
    --num_samples 16
    --batch_size 16
    --dataloader_num_workers 1
)

uv run --frozen python -m src.edit_regen.evaluation.regen "${COMMON[@]}" --seed 42

for task in \
    privasis_zero_vanilla_validation \
    privasis_zero_vanilla_test \
    privasis_zero_hard_validation \
    privasis_zero_hard_test \
    privasis_zero_corpus_10k
do
    uv run --frozen python -m src.edit_regen.evaluation.regen \
        "${COMMON[@]}" \
        --dataset_task "$task" \
        --seed 42
done
