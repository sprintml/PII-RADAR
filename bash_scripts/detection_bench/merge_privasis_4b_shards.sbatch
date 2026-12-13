#!/usr/bin/env bash
# Stitch the shard files written by run_scrub_privasis_4b.sbatch into one output per benchmark. Only the three
# inputs that were split need it (nemotron 6, redact_full 3, pii_masking_300k 2); the other four benchmarks are
# single-shard and were written straight to their final path. A tag spans several array tasks, so the merge
# cannot live inside one. Submit from the repository root:
#     sbatch --dependency=afterok:<array job id> bash_scripts/detection_bench/merge_privasis_4b_shards.sbatch
# `run_scrub --num-shards` shards contiguously, so index order restores corpus order. PYTHON_BIN overrides the
# interpreter.
#SBATCH --job-name=privasis_4b_merge
#SBATCH --mem=32G
#SBATCH -c 2
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_privasis_4b_merge.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}

MODE="${SCRUB_MODE:-replace}"
TAG=privasis_cleaner_4b
if [[ "$MODE" != "remove" ]]; then
    TAG="${TAG}_${MODE}"
fi

for parent in nemotron_test redact_full pii_masking_300k_validation; do
    output="data/detection_bench/scrubbed/${parent}/documents.${TAG}.jsonl"
    if [[ -f "$output" ]]; then
        echo "skip: $output already exists"
        continue
    fi
    echo "merging $parent / $TAG"
    "$PYTHON_BIN" -m src.detection_bench.commands.merge_scrub_shards \
        --shards-dir "data/detection_bench/scrubbed/${parent}/shards" \
        --split documents \
        --scrubber "$TAG" \
        --output "$output"
    echo "wrote $output ($(wc -l < "$output") rows)"
done

echo "merge finished"
