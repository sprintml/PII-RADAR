#!/usr/bin/env bash
# Replaced-span and gold tables for the shape notebook (src/detection_bench/commands/extract_replaced_spans.py): one
# eval-identical pass per rewriter benchmark output, cached under data/detection_bench/eval/benchmarks/replaced_spans/.
# Up-to-date tables are skipped. Submit from the repository root (extra arguments go to the command):
#     sbatch bash_scripts/detection_bench/extract_replaced_spans.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=replaced_spans
#SBATCH --gres=gpu:0
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_replaced_spans.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-python}

echo "host=$(hostname) job=$SLURM_JOB_ID args=$*"
"$PYTHON_BIN" -m src.detection_bench.commands.extract_replaced_spans --workers "${WORKERS:-16}" "$@"

echo "finished extract_replaced_spans"
