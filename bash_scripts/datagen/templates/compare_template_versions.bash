#!/usr/bin/env bash
#SBATCH --job-name=compare_templates
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/datagen_compare_templates-%j.out

# CPU only. Walks two template builds of one source in lockstep (v2 -> v3 by default) and fails on any difference
# the newer version does not allow. Submit from the repository root:
#
#   sbatch --export=ALL,SOURCE=privasis bash_scripts/datagen/templates/compare_template_versions.bash
#   sbatch --export=ALL,SOURCE=openpii,OLD_ROOT=/storage4/scronion/dataset_templates,NEW_ROOT=/storage4/scronion/dataset_templates_v2 \
#       bash_scripts/datagen/templates/compare_template_versions.bash      # v1 -> v2
# Slurm does not create the log directory: mkdir -p outputs/logs before the first sbatch.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1

SOURCE="${SOURCE:?set SOURCE=openpii or privasis}"
OLD_ROOT="${OLD_ROOT:-/storage4/scronion/dataset_templates_v2}"
NEW_ROOT="${NEW_ROOT:-/storage4/scronion/dataset_templates_v3}"
echo "source=$SOURCE old=$OLD_ROOT new=$NEW_ROOT host=$(hostname)"
"$PYTHON" -m src.edit_regen.datagen.commands.compare_template_versions --source "$SOURCE" \
    --old-root "$OLD_ROOT" --new-root "$NEW_ROOT"
