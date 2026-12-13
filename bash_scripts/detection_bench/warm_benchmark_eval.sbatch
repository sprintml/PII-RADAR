#!/usr/bin/env bash
# Re-score every scrubbed benchmark file whose eval cache is stale (a new EVAL_VERSION, a rewritten output) on the
# cluster, then refresh the stranger-null calibration. Submit from the repository root:
#     sbatch bash_scripts/detection_bench/warm_benchmark_eval.sbatch
# `SCRUBBERS="radar pplx" sbatch ...` limits the run to those tags; the default is every tag on disk. Chain the
# notebook behind it with
# `sbatch --dependency=afterok:<jobid> bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch`.
# The scorer's generic-word policy comes from BENCHMARK_EVAL_GENERIC_WORDS (default `count`, the detection tables);
# warm radar_abl_* / radar_ckpts_* tags for their tables with BENCHMARK_EVAL_GENERIC_WORDS=ignore in the submitting
# environment, as submit_radar_ablations.sh does. PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=warm_bench_eval
#SBATCH --gres=gpu:0
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_warm_benchmark_eval.log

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
WORKERS="${WORKERS:-16}"
if [[ -z "${SCRUBBERS:-}" ]]; then
    SCRUBBERS="$(ls data/detection_bench/scrubbed/*/documents.*.jsonl | sed 's#.*/documents\.\(.*\)\.jsonl#\1#' | sort -u | tr '\n' ' ')"
fi

echo "host=$(hostname) job=$SLURM_JOB_ID workers=$WORKERS scrubbers=$SCRUBBERS"
ARGS=()
for tag in $SCRUBBERS; do
    ARGS+=(--scrubber "$tag")
done
# `FORCE=1` re-scores caches that look current (a tag scored before it was registered as a rewriter).
if [[ -n "${FORCE:-}" ]]; then
    ARGS+=(--force)
fi
"$PYTHON_BIN" -m src.detection_bench.commands.warm_benchmark_eval "${ARGS[@]}" --workers "$WORKERS"

echo "finished warm_benchmark_eval"
