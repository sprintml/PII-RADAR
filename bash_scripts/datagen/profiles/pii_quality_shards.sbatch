#!/usr/bin/env bash
#SBATCH --job-name=pii_quality_shards
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --mem=20G
#SBATCH -c 3
#SBATCH --ntasks=1
#SBATCH --output=slurm-%x-%A_%a.out

# CPU only. One array task grades one shard of a dataset with `pii_quality validate`; the array index is offset by
# SHARD_OFFSET so a run can be split between the cluster and a local pool (local takes 0..OFFSET-1, the array the
# rest). Submit from the repo root with the project environment active:
#
#   sbatch --array=0-31 --export=ALL,DATASET=synth_profiles_10m,NUM_SHARDS=32,REFERENCE_DATE=2026-09-02 \
#       bash_scripts/datagen/profiles/pii_quality_shards.sbatch
#
# Then merge the shards:
#   python -m src.edit_regen.datagen.commands.pii_quality report --out-dir "$OUT_DIR" --dataset "$DATASET"
#
# Adapted from pii_masker's slurms/pii_quality_shards.sbatch.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

DATASET="${DATASET:?set DATASET, e.g. synth_profiles_10m}"
OUT_DIR="${OUT_DIR:-/data2/bartekmarek/PII_screp}"
NUM_SHARDS="${NUM_SHARDS:?set NUM_SHARDS}"
SHARD_OFFSET="${SHARD_OFFSET:-0}"
REFERENCE_DATE="${REFERENCE_DATE:-2026-09-02}"
SHARD_INDEX=$((SHARD_OFFSET + ${SLURM_ARRAY_TASK_ID:-0}))

echo "dataset=$DATASET shard=$SHARD_INDEX/$NUM_SHARDS out=$OUT_DIR ref=$REFERENCE_DATE host=$(hostname)"
python -m src.edit_regen.datagen.commands.pii_quality validate \
    --dataset "$DATASET" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$SHARD_INDEX" \
    --out-dir "$OUT_DIR" \
    --reference-date "$REFERENCE_DATE"
