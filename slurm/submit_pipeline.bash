#!/usr/bin/env bash

set -euo pipefail
cd /storage1/antoni/regen_train
mkdir -p slurm/logs

if [ "$#" -eq 0 ]; then
    set -- dataset/privasis_synthetic=smoke
fi
printf -v REGEN_CONFIG_OVERRIDES '%s\n' "$@"
export REGEN_CONFIG_OVERRIDES

CACHE_JOB=$(sbatch --parsable --export=ALL slurm/cache.sbatch)
PREFLIGHT_JOB=$(sbatch --parsable --export=ALL --dependency="afterok:${CACHE_JOB}" slurm/preflight.sbatch)
TRAIN_JOB=$(sbatch --parsable --export=ALL --dependency="afterok:${PREFLIGHT_JOB}" slurm/train.sbatch)
EVAL_JOB=$(sbatch --parsable --export=ALL --dependency="afterok:${TRAIN_JOB}" slurm/evaluate.sbatch)

printf 'config_override=%s\n' "$@"
echo "cache=${CACHE_JOB}"
echo "preflight=${PREFLIGHT_JOB}"
echo "train=${TRAIN_JOB}"
echo "evaluation=${EVAL_JOB}"
