#!/usr/bin/env bash

set -uo pipefail

echo "$(date -Is) starting wandb sync loop"

WANDB_DIR="/p/project1/hai_1179/regen_train/wandb/wandb"
INTERVAL=120
MIN_AGE_MINUTES=5
# A run with no file written in this long is treated as finished/crashed: sync
# it once more, then stop touching it so dead runs don't get replayed forever.
STALE_MINUTES="${STALE_MINUTES:-60}"
STATE_DIR="$WANDB_DIR/.sync_loop_state"
DONE_DIR="$WANDB_DIR/.sync_loop_done"
mkdir -p "$STATE_DIR" "$DONE_DIR"

# Newest mtime of any file in the run, ignoring the markers wandb itself drops
# when a sync completes (otherwise every sync would look like new data).
run_newest_mtime() {
    find "$1" -type f ! -name '*.synced' -printf '%T@\n' 2>/dev/null \
        | sort -n | tail -1 | cut -d. -f1
}

while true; do
    while IFS= read -r -d '' run; do
        name=$(basename "$run")
        marker="$DONE_DIR/$name"
        state="$STATE_DIR/$name"

        if [[ -e $marker ]]; then
            continue
        fi

        newest=$(run_newest_mtime "$run")
        if [[ -z $newest ]]; then
            continue
        fi

        if [[ -e $state ]] && (( newest <= $(cat "$state") )); then
            # Nothing written since the last successful sync.
            if (( ($(date +%s) - newest) / 60 >= STALE_MINUTES )); then
                echo "$(date -Is) run looks finished, no further syncs: $run"
                touch "$marker"
            fi
            continue
        fi

        echo "$(date -Is) syncing $run"

        if WANDB_MODE=online wandb sync --legacy --append --include-synced "$run"; then
            echo "$(date -Is) sync succeeded: $run"
            echo "$newest" > "$state"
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
