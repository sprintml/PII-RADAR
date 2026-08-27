#!/usr/bin/env bash

set -euo pipefail
cd /storage1/antoni/regen_train
mkdir -p slurm/logs

CACHE_JOB=$(sbatch --parsable slurm/cache.sbatch)
PREFLIGHT_JOB=$(sbatch --parsable --dependency="afterok:${CACHE_JOB}" slurm/preflight.sbatch)
TRAIN_JOB=$(sbatch --parsable --dependency="afterok:${PREFLIGHT_JOB}" slurm/train.sbatch)
EVAL_JOB=$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" slurm/evaluate.sbatch)

echo "cache=${CACHE_JOB}"
echo "preflight=${PREFLIGHT_JOB}"
echo "train=${TRAIN_JOB}"
echo "evaluation=${EVAL_JOB}"
