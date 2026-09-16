#!/usr/bin/env bash
# Build the profile-LM cache on CISPA. Absolute entrypoint: cispa_run.bash
# execs `srun --container-image=... bash "$@"` with no --container-workdir, so
# this script cds to the repository itself and calls the image's own venv.

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
SOURCE_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/dataset_training
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

exec /opt/venv/bin/python -m src.edit_regen.data.commands.precompute_profile_lm \
    --source-root "$SOURCE_ROOT" \
    "$@"
