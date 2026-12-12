#!/usr/bin/env bash

# Stack one run's InfoRMIA CSVs into reference pickles, bootstrap the PII-level
# attack on every treatment and on the unscrubbed models' copy of each
# treatment's missed PII, and count the per-type detection rates.
#
#   sbatch [--dependency=afterok:<informia job>] \
#       bash_scripts/leakage/analysis/informia_pickles_and_eval.bash <method> [evaluate_mia args ...]
#
#   e.g. long_stories_short, long_stories_short_random, gemma_long_stories, olmo7b_long_stories, olmo_long_stories_dclm
#
# Reads outputs/leakage/informia/<method>/<model>_ref_<i>/<dataset>.csv and
# writes under outputs/leakage/results/<method>/:
#   reference_pii_losses/<model>/<dataset>.pkl
#   reference_pii_losses/privasis_informia_4refs_raw.csv                      (treatments)
#   reference_pii_losses/privasis_informia_4refs_long_stories_scenario0_fn_raw.csv (unscrubbed transfer)
#   detection_rates.yaml
# The transfer CSV needs the unscrubbed run's (olmo_long_stories_scenario0_ref_<i>) CSVs
# under the same <method>. Run from the repository root, or submit from it.
# PYTHON overrides the interpreter (default: .venv/bin/python, else python).
# Slurm does not create the log directory: mkdir -p outputs/logs/leakage before the first sbatch.

#SBATCH --partition=all
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=leakage_informia_eval
#SBATCH --output=outputs/logs/leakage/informia_eval-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 METHOD [EVALUATE_MIA_ARG ...]" >&2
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
WORKERS=${SLURM_CPUS_PER_TASK:-8}

"$PYTHON" -m src.edit_regen.leakage.analysis.prepare_reference_losses \
    --methods "$METHOD" \
    --target-column pii_losses \
    --parallel "$(( WORKERS < 4 ? WORKERS : 4 ))" \
    --force

"$PYTHON" -m src.edit_regen.leakage.analysis.evaluate_mia \
    --method "$METHOD" \
    --score informia \
    --parallel "$WORKERS" \
    "$@"

"$PYTHON" -m src.edit_regen.leakage.analysis.detection_rates --method "$METHOD"

echo "done $(date '+%F %T')"
