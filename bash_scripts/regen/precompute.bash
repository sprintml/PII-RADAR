#!/usr/bin/env bash

set -euo pipefail

export TOKENIZERS_PARALLELISM=false

uv run --frozen python -m src.edit_regen.data.precompute_synthetic_pii \
    "$@"
