#!/usr/bin/env bash
# Build the paired 10M profile cache on CISPA. Absolute entrypoint:
# cispa_run.bash execs `srun --container-image=... bash "$@"` with no
# --container-workdir, so this cds to the repository and calls the image's venv.
#
# CPU only. Submit it with, e.g.:
#   sbatch --partition=wdr,xe8545 --nodes=1 --ntasks=1 --cpus-per-task=128 \
#          --gres=none --time=12:00:00 --job-name=10m_city \
#          bash_scripts/cispa_run.bash \
#          /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train/bash_scripts/cispa_10m_profiles_cache.bash \
#          --workers 128 --output data/10M_profiles/cache/<name>

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
SOURCE_ROOT="$REPOSITORY_ROOT/data/sources/dataset_training"
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

exec /opt/venv/bin/python -m src.edit_regen.data.commands.precompute_10m_profiles \
    --source-root "$SOURCE_ROOT" \
    "$@"
