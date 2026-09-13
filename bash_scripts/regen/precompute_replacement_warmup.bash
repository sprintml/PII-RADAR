#!/usr/bin/env bash

set -euo pipefail

export TOKENIZERS_PARALLELISM=false

python -m src.edit_regen.data.commands.precompute_replacement_warmup \
    "$@"
