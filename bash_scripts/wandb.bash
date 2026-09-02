#!/usr/bin/env bash

set -uo pipefail

echo "$(date -Is) starting wandb sync loop"

WANDB_DIR="/p/project1/hai_1179/regen_train/wandb/wandb"
INTERVAL=120
MIN_AGE_MINUTES=5

while true; do
    while IFS= read -r -d '' run; do
        echo "$(date -Is) syncing $run"

        if WANDB_MODE=online wandb sync --legacy "$run"; then
            echo "$(date -Is) sync succeeded: $run"
        else
            echo "$(date -Is) sync failed: $run" >&2
        fi
    done < <(
        find "$WANDB_DIR" \
            -maxdepth 1 \
            -type d \
            -name 'offline-run-*' \
            -mmin "+${MIN_AGE_MINUTES}" \
            -print0
    )

    echo "$(date -Is) sleeping for $INTERVAL seconds"
    sleep "$INTERVAL"
done