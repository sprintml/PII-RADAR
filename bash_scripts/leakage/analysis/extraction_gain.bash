#!/usr/bin/env bash

# Score one run's greedy-extraction generations and compute the extractability gain
# of every treatment over the unscrubbed control (Tab. 16, Fig. 2 right, Tab. 1).
#
#   sbatch [--dependency=afterok:<extraction job>] \
#       bash_scripts/leakage/analysis/extraction_gain.bash <method> [extraction_records args ...]
#
#   e.g. long_stories --prompt-cut tokalign
#
# Reads outputs/leakage/extraction/<method>/<model_dir>/*_extract*.json and
# writes under outputs/leakage/results/<method>/:
#   extraction/<model_dir>.parquet                (the visualization's extraction records)
#   extraction_gain/gain_ci.csv, gain_by_type.csv, gain_totals.csv
# The unscrubbed control (<arch>_<dataset>_[only_]scenario0_ref_0...) must be among the
# model directories. Run from the repository root, or submit from it.
# PYTHON overrides the interpreter (default: .venv/bin/python, else python).
# Slurm does not create the log directory: mkdir -p outputs/logs/leakage before the first sbatch.

#SBATCH --partition=all
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --job-name=leakage_extraction_gain
#SBATCH --output=outputs/logs/leakage/extraction_gain-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 METHOD [EXTRACTION_RECORDS_ARG ...]" >&2
    exit 2
fi
METHOD=$1
shift

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z ${PYTHON:-} ]]; then
    PYTHON=python
    [[ -x .venv/bin/python ]] && PYTHON=.venv/bin/python
fi
export PYTHONUNBUFFERED=1

"$PYTHON" -m src.edit_regen.leakage.analysis.extraction_records --method "$METHOD" --force "$@"
"$PYTHON" -m src.edit_regen.leakage.analysis.extraction_gain --method "$METHOD"

echo "done $(date '+%F %T')"
