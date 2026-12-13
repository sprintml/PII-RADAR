#!/usr/bin/env bash
# Rank-frequency curves of the rewriters' surrogate pools (src/detection_bench/commands/plot_value_ranks.py, written
# to outputs/detection_bench/value_ranks/), with its unit tests first. Loads ~80 span-eval caches (hundreds of MB of
# JSON) and computes the missing ones, so it runs on the cluster.
# Submit from the repository root: sbatch bash_scripts/detection_bench/plot_value_ranks.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=value_ranks
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_value_ranks.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
PYTHON_BIN=${PYTHON_BIN:-python}

echo "host=$(hostname) job=$SLURM_JOB_ID"
"$PYTHON_BIN" -m pytest tests/detection_bench/benchmarks/test_value_ranks.py -q
"$PYTHON_BIN" -m src.detection_bench.commands.plot_value_ranks --workers 8

echo "finished plot_value_ranks"
