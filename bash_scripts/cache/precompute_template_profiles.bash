#!/usr/bin/env bash

set -euo pipefail

export TOKENIZERS_PARALLELISM=false

python -m src.radar.data.commands.precompute_template_profiles \
    "$@"
