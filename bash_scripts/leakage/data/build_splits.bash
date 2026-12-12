#!/usr/bin/env bash

# Rebuild every Long Stories (Short) member / non-member split (CPU only).
#
#   sbatch bash_scripts/leakage/data/build_splits.bash                 # paper + Appx. C.8 treatments
#   sbatch bash_scripts/leakage/data/build_splits.bash --group paper   # or any build_splits arguments
#   COMPARE=/storage1/antoni/multimodal_memorization/nemotron \
#       sbatch bash_scripts/leakage/data/build_splits.bash             # check against the source, write nothing
#
# Inputs (bash_scripts/leakage/data/fetch_inputs.bash puts them in place):
#   data/leakage/long_stories_short/scrubbed/long_stories_english{.json,.<scrubber>.jsonl}
#   data/leakage/long_stories_short/profiles.json
# Writes outputs/leakage/splits/<treatment>/text_pretrain_{members,non_members}.json
# (+ pii_floor_injected.json and *_stats.json); bases are built before what derives from them.
# Run from the repository root, or submit from it. PYTHON overrides the interpreter.
# Slurm does not create the log directory: mkdir -p outputs/logs/leakage before the first sbatch.

#SBATCH --partition=all
#SBATCH --mem=48G
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --job-name=leakage_build_splits
#SBATCH --output=outputs/logs/leakage/build_splits-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z ${PYTHON:-} ]]; then
    PYTHON=python
    [[ -x .venv/bin/python ]] && PYTHON=.venv/bin/python
fi
export PYTHONUNBUFFERED=1

ARGS=("$@")
[[ ${#ARGS[@]} -eq 0 ]] && ARGS=(--group all)
[[ -n ${COMPARE:-} ]] && ARGS+=(--compare-root "$COMPARE")

"$PYTHON" -m src.edit_regen.leakage.data.build_splits "${ARGS[@]}"
