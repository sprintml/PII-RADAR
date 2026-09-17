#!/usr/bin/env bash
# Accept a built template-profile cache on CISPA (reads only, one core).

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

exec /opt/venv/bin/python -m src.edit_regen.data.commands.check_template_cache "$@"
