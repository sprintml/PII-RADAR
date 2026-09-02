#!/usr/bin/env bash

set -uo pipefail

echo "$(date -Is) starting wandb sync loop"

WANDB_DIR="/p/project1/hai_1179/regen_train/wandb/wandb"
INTERVAL=120
MIN_AGE_MINUTES=5
# A run with no file written in this long is treated as finished/crashed: sync
# it once more, then stop touching it so dead runs don't get replayed forever.
STALE_MINUTES="${STALE_MINUTES:-60}"
DONE_DIR="$WANDB_DIR/.sync_loop_done"
mkdir -p "$DONE_DIR"

run_is_stale() {
    local run=$1 newest now
    newest=$(find "$run" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    [[ -z $newest ]] && return 1
    now=$(date +%s)
    (( (now - ${newest%.*}) / 60 >= STALE_MINUTES ))
}

while true; do
    while IFS= read -r -d '' run; do
        marker="$DONE_DIR/$(basename "$run")"
        if [[ -e $marker ]]; then
            continue
        fi

        echo "$(date -Is) syncing $run"

        if WANDB_MODE=online wandb sync --legacy --append --include-synced "$run"; then
            echo "$(date -Is) sync succeeded: $run"
            if run_is_stale "$run"; then
                echo "$(date -Is) run looks finished, no further syncs: $run"
                touch "$marker"
            fi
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