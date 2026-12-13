#!/usr/bin/env bash
# Replacement-outcome tables and figures for the rewriters on the benchmarks
# (src/detection_bench/commands/plot_surrogate_outcomes.py, written to outputs/detection_bench/surrogate_outcomes/):
# placeholder / wrong shape / fails validator / valid over the verifiable kinds. Reads the replaced-span tables and
# builds the missing ones (one eval-identical pass per rewriter output), so it runs on the cluster.
# Submit from the repository root: sbatch bash_scripts/detection_bench/plot_surrogate_outcomes.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=surrogate_outcomes
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_surrogate_outcomes.log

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
"$PYTHON_BIN" -m src.detection_bench.commands.plot_surrogate_outcomes --workers 8

echo "finished plot_surrogate_outcomes"
