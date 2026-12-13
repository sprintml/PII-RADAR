#!/usr/bin/env bash
# One merged rewriter output per task. Pass a newline-delimited input manifest. Submit from the repository root:
# sbatch --array=0-115%8 bash_scripts/detection_bench/mask_rewriter_edits_array.sbatch \
#     outputs/logs/detection_bench/scrub/manifest.txt
#SBATCH --job-name=mask_all
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_mask_rewriter_edits.log

set -euo pipefail
# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
manifest="${1:?Pass the input manifest}"
INPUTS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$manifest")
test -n "$INPUTS"
test -f "$INPUTS"
export INPUTS
export EXTRA_ARGS=--overwrite
exec bash bash_scripts/detection_bench/mask_rewriter_edits.sbatch
