#!/usr/bin/env bash
# Execute the archived rewriter notebook (src/detection_bench/commands/execute_rewriter_notebook.py) on the cluster,
# one worker per allocated CPU. Submit from the repository root:
#     sbatch bash_scripts/detection_bench/run_benchmark_rewriter_eval.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=rewriter_eval
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_rewriter_eval.log
set -euo pipefail
# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
"$PYTHON_BIN" -m src.detection_bench.commands.execute_rewriter_notebook --workers "${SLURM_CPUS_PER_TASK:-4}"
