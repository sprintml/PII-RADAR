#!/usr/bin/env bash
#SBATCH --job-name=templates_radar
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/datagen_templates_radar-%j.out

# CPU only. Rebuilds the single-person templates that `regen_new_better` trains on: the v1 <TYPE>-placeholder
# templates (19 types) of OpenPII and Privasis-Zero, every shard, then each source's manifest and check_templates.
# The training caches read the shipped copy, /storage4/scronion/dataset_templates (TEMPLATES_ROOT); this script never
# writes there, so OUT_ROOT is required. Submit from the repository root:
#
#   sbatch --export=ALL,OUT_ROOT=/storage4/scronion/dataset_templates_v1_rebuild \
#       bash_scripts/datagen/templates/build_templates_radar.bash
#   sbatch --export=ALL,OUT_ROOT=<root>,SOURCES=privasis bash_scripts/datagen/templates/build_templates_radar.bash
#
# The 32 shards cut the inputs exactly as the shipped build did, so shard <i> of the rebuild holds the rows of shard
# <i> there. Builds resume per shard; OVERWRITE=1 redoes shards that already exist. CHECK=0 skips check_templates.
# PYTHON overrides the interpreter (default: the repository's .venv).
# Slurm does not create the log directory: mkdir -p outputs/logs before the first sbatch.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1

SHIPPED_ROOT=/storage4/scronion/dataset_templates
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT to a new root; $SHIPPED_ROOT is what training reads}"
if [[ "$(realpath -m "$OUT_ROOT")" == "$(realpath -m "$SHIPPED_ROOT")" ]]; then
    echo "OUT_ROOT is the shipped v1 root $SHIPPED_ROOT; pick another directory." >&2
    exit 2
fi
SOURCES="${SOURCES:-openpii privasis}"
NUM_SHARDS=32
WORKERS="${WORKERS:-32}"
OVERWRITE_ARGS=()
if [[ "${OVERWRITE:-0}" == 1 ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi

echo "sources=$SOURCES out=$OUT_ROOT shards=$NUM_SHARDS workers=$WORKERS overwrite=${OVERWRITE:-0} host=$(hostname)"
for source in $SOURCES; do
    echo "=== $source $(date -Is)"
    "$PYTHON" -m src.edit_regen.datagen.commands.build_templates build --source "$source" --out-root "$OUT_ROOT" \
        --num-shards "$NUM_SHARDS" --workers "$WORKERS" --template-version 1 "${OVERWRITE_ARGS[@]}"
    "$PYTHON" -m src.edit_regen.datagen.commands.build_templates finalize --source "$source" --out-root "$OUT_ROOT"
    if [[ "${CHECK:-1}" == 1 ]]; then
        "$PYTHON" -m src.edit_regen.datagen.commands.check_templates --source "$source" --out-root "$OUT_ROOT"
    fi
done
echo "=== done $(date -Is)"
