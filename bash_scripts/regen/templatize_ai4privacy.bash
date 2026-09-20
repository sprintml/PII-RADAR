#!/usr/bin/env bash

set -euo pipefail

python -m src.edit_regen.data.commands.templatize_ai4privacy \
    "$@"
