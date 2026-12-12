#!/usr/bin/env bash
#SBATCH --job-name=profiles_v2
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

# CPU only. Writes the v2 profile roots beside v1, which is only read: both full sets copied with a `generic_id`
# column (unique across the two sets, then checked against v1), the 29-column training view of each, and its fill
# report. Submit from the repo root with the project environment active:
#
#   sbatch bash_scripts/datagen/profiles/build_profiles_v2.sbatch
#   FULL_V2=/tmp/full_v2 TRAINING_V2=/tmp/training_v2 sbatch bash_scripts/datagen/profiles/build_profiles_v2.sbatch
#
# Adapted from pii_masker's slurms/build_profiles_v2.sbatch (job 494915 built /storage4/scronion/dataset_*_v2).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

FULL_V1="${FULL_V1:-/storage4/scronion/dataset_full}"
FULL_V2="${FULL_V2:-/storage4/scronion/dataset_full_v2}"
TRAINING_V2="${TRAINING_V2:-/storage4/scronion/dataset_training_v2}"
WORKERS="${WORKERS:-8}"

echo "full_v1=$FULL_V1 full_v2=$FULL_V2 training_v2=$TRAINING_V2 workers=$WORKERS host=$(hostname)"
python -m src.edit_regen.datagen.commands.add_generic_ids --full-root "$FULL_V1" --out-root "$FULL_V2" --workers "$WORKERS"
for SET in profiles mockaroo_profiles; do
    python -m src.edit_regen.datagen.commands.export_training_profiles \
        --full-root "$FULL_V2/$SET" --out "$TRAINING_V2/$SET" --workers "$WORKERS"
    python -m src.edit_regen.datagen.commands.report_profile_fill \
        --root "$TRAINING_V2/$SET" --out "$TRAINING_V2/$SET/fill_report.md"
done
echo "done"
