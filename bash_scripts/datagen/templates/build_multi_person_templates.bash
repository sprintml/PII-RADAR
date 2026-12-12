#!/usr/bin/env bash
#SBATCH --job-name=multi_person
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/datagen_multi_person_templates-%j.out

# CPU only. The 2026-10-06 multi-person pilot (/storage4/scronion/dataset_templates/multi_person,
# datagen/templates/multi_person.py): census of every OpenPII and Privasis v1 template, quotas, build, the template
# checker, the contract checks and the report. Submit from the repository root:
#
#   sbatch bash_scripts/datagen/templates/build_multi_person_templates.bash                 # every step
#   sbatch --export=ALL,STEPS="plan build check report" bash_scripts/datagen/templates/build_multi_person_templates.bash
#   sbatch --export=ALL,EXTRA="--per-k 1=10000,2=15000,3=15000,4=40000" \
#       bash_scripts/datagen/templates/build_multi_person_templates.bash
#
# The census and the quotas go to datagen.common.paths.DATA_DIR/templates/multi_person (pii_masker's data directory).
# Slurm does not create the log directory: mkdir -p outputs/logs before the first sbatch.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
PYTHON="${PYTHON:-.venv/bin/python}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

OUT_ROOT="${OUT_ROOT:-/storage4/scronion/dataset_templates}"
WORKERS="${WORKERS:-32}"
STEPS="${STEPS:-census plan build check_templates check report}"
EXTRA="${EXTRA:-}"
MODULE=src.edit_regen.datagen.commands.build_multi_person_templates

echo "steps=$STEPS out=$OUT_ROOT workers=$WORKERS extra=$EXTRA host=$(hostname) job=${SLURM_JOB_ID:-}"
for step in $STEPS; do
    echo "=== $step $(date -Is)"
    case "$step" in
        census) "$PYTHON" -m "$MODULE" census --workers "$WORKERS" ;;
        # shellcheck disable=SC2086 # EXTRA is a list of options
        plan) "$PYTHON" -m "$MODULE" plan $EXTRA ;;
        # shellcheck disable=SC2086
        build) "$PYTHON" -m "$MODULE" build --workers "$WORKERS" --out-root "$OUT_ROOT" --overwrite $EXTRA ;;
        check_templates) "$PYTHON" -m src.edit_regen.datagen.commands.check_templates --source multi_person \
            --out-root "$OUT_ROOT" ;;
        check) "$PYTHON" -m "$MODULE" check --workers 8 --out-root "$OUT_ROOT" ;;
        report) "$PYTHON" -m "$MODULE" report --out-root "$OUT_ROOT" ;;
        eval-set) "$PYTHON" -m "$MODULE" eval-set --out-root "$OUT_ROOT" ;;
        *) echo "unknown step $step" >&2; exit 2 ;;
    esac
done
echo "=== done $(date -Is)"
