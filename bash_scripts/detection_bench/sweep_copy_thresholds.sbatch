#!/usr/bin/env bash
# Re-sweep PII-RADAR's copy-threshold grid over every scrubbed file that recorded its gate, benchmarks first and the
# story corpora after. Submit from the repository root:
#     sbatch bash_scripts/detection_bench/sweep_copy_thresholds.sbatch
# A SWEEP_VERSION bump (10: `char_full`, the strict character recall) makes every cache stale, and the notebook
# would otherwise recompute them inside its kernel. `SCRUBBERS="radar_text" sbatch ...` limits the run to those
# tags; the default is every tag that carries the gate column. Chain the notebook behind it with
# `sbatch --dependency=afterok:<jobid> bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch`.
# The scorer's generic-word policy comes from BENCHMARK_EVAL_GENERIC_WORDS (default `count`, the paper's threshold
# sweep); sweep radar_abl_* / radar_ckpts_* tags for their tables with BENCHMARK_EVAL_GENERIC_WORDS=ignore in the
# submitting environment. PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=sweep_copy_thr
#SBATCH --gres=gpu:0
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_sweep_copy_thresholds.log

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
WORKERS="${WORKERS:-8}"

echo "host=$(hostname) job=$SLURM_JOB_ID workers=$WORKERS scrubbers=${SCRUBBERS:-all}"
ARGS=()
for tag in ${SCRUBBERS:-}; do
    ARGS+=(--scrubber "$tag")
done

"$PYTHON_BIN" -m src.detection_bench.commands.sweep_copy_thresholds "${ARGS[@]}" --family benchmark --workers "$WORKERS"
"$PYTHON_BIN" -m src.detection_bench.commands.sweep_copy_thresholds "${ARGS[@]}" --family corpus --workers "$WORKERS"

echo "finished sweep_copy_thresholds"
