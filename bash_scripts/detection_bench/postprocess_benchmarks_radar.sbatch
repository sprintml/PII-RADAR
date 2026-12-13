#!/usr/bin/env bash
# CPU follow-up to `run_scrub_benchmarks_radar.sbatch`: once the seven `documents.radar.jsonl` files exist,
# extract their blind-MIA span populations (existence-cached, so only the missing parquets are built), score
# them into the benchmark eval caches, sweep PII-RADAR's copy threshold over the gate each output recorded, refresh
# the stranger-null calibration and the scrub cost ledger. Submit from the repository root with
# `--dependency=afterok:<array id>`; the notebooks then open onto warm caches:
#     sbatch --dependency=afterok:<array id> bash_scripts/detection_bench/postprocess_benchmarks_radar.sbatch
# `SCRUBBER=radar_redact sbatch ...` does the same for the `--mode redact` outputs of the *_radar_redact array.
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=post_radar
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_postprocess_radar.log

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
SCRUBBER="${SCRUBBER:-radar}"

echo "host=$(hostname) job=$SLURM_JOB_ID scrubber=$SCRUBBER"
for f in data/detection_bench/scrubbed/*/documents.${SCRUBBER}.jsonl; do
    echo "$(wc -l < "$f") $f"
done

"$PYTHON_BIN" -m src.detection_bench.commands.extract_benchmark_populations --workers 6
"$PYTHON_BIN" -m src.detection_bench.commands.warm_benchmark_eval --scrubber "$SCRUBBER" --workers 4
"$PYTHON_BIN" -m src.detection_bench.commands.sweep_copy_thresholds --scrubber "$SCRUBBER" --family benchmark --workers 4
"$PYTHON_BIN" -m src.detection_bench.commands.scrub_cost_report

echo "finished postprocess for $SCRUBBER"
