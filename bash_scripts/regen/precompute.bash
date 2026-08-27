#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <method_name> <config_name> [precompute options]"
    exit 1
fi

METHOD_NAME=$1
CONFIG_NAME=$2
shift 2

export TOKENIZERS_PARALLELISM=false

python -m src.edit_regen.data.precompute_synthetic_pii \
    --method "$METHOD_NAME" \
    --config "$CONFIG_NAME" \
    "$@"
