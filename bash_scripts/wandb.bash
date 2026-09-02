#!/usr/bin/env bash
set -uo pipefail

echo "$(date -Is) starting wandb sync loop"
WANDB_DIR="/p/project1/hai_1179/regen_train/wandb"
INTERVAL=300
MIN_AGE_MINUTES=10

while true; do
    find "$WANDB_DIR" \
        -maxdepth 1 \
        -type d \
        -name 'offline-run-*' \
        -mmin "+${MIN_AGE_MINUTES}" \
        -print0 |
    while IFS= read -r -d '' run; do
        echo "$(date -Is) syncing $run"
        wandb sync "$run" || true
    done
    echo "$(date -Is) sleeping for $INTERVAL seconds"
    sleep "$INTERVAL"
done