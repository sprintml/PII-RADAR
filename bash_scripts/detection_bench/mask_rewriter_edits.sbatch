#!/usr/bin/env bash
# Masked twins of rewriter outputs (src/detection_bench/commands/mask_rewriter_edits.py): every region a rewriter
# edited in its source text becomes `[MASKED]`, written as `<split>.<scrubber>_masked.jsonl` beside each input. Unit
# tests run first. ~35 ms per 4k-character story, so a 22.6k-story file takes about a quarter of an hour.
#
# Submit from the repository root:
#     sbatch bash_scripts/detection_bench/mask_rewriter_edits.sbatch   # Privasis Cleaner 0.6B + 4B on the Nemotron stories
#     INPUTS="data/detection_bench/scrubbed/<benchmark>/documents.<rewriter>.jsonl ..." \
#         sbatch bash_scripts/detection_bench/mask_rewriter_edits.sbatch
#
# An existing twin is skipped; EXTRA_ARGS=--overwrite rebuilds it. PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=mask_edits
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_mask_rewriter_edits.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

PYTHON_BIN=${PYTHON_BIN:-python}
INPUTS="${INPUTS:-data/detection_bench/scrubbed/external/nemotron_english.privasis_cleaner.jsonl data/detection_bench/scrubbed/external/nemotron_english.privasis_cleaner_4b.jsonl}"

echo "host=$(hostname) job=$SLURM_JOB_ID inputs=$INPUTS"

"$PYTHON_BIN" -m pytest tests/detection_bench/benchmarks/test_edit_masks.py -q -p no:cacheprovider

args=()
for input in $INPUTS; do
    args+=(--input "$input")
done
"$PYTHON_BIN" -m src.detection_bench.commands.mask_rewriter_edits "${args[@]}" ${EXTRA_ARGS:-}

echo "finished mask_rewriter_edits"
