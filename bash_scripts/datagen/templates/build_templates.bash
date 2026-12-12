#!/usr/bin/env bash
#SBATCH --job-name=build_templates
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/datagen_build_templates-%j.out

# CPU only. Builds every shard of one source of the <TYPE>-placeholder template dataset, then its manifest, then
# check_templates. Submit from the repository root:
#
#   sbatch --export=ALL,SOURCE=openpii bash_scripts/datagen/templates/build_templates.bash
#   sbatch --export=ALL,SOURCE=privasis bash_scripts/datagen/templates/build_templates.bash
#
# v3 by default; the v1 and v2 roots (/storage4/scronion/dataset_templates{,_v2}) are still read and must not be
# rebuilt in place (the build refuses a directory built as another version). TEMPLATE_VERSION=2 reproduces v2 (pass
# OUT_ROOT too). OVERWRITE=1 rebuilds shards that already exist (only ever for the version the directory was built
# as); CHECK=0 skips check_templates, e.g. to run it as its own job beside the jobs that read the build.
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

SOURCE="${SOURCE:?set SOURCE=openpii or privasis}"
OUT_ROOT="${OUT_ROOT:-/storage4/scronion/dataset_templates_v3}"
TEMPLATE_VERSION="${TEMPLATE_VERSION:-3}"
NUM_SHARDS="${NUM_SHARDS:-32}"
WORKERS="${WORKERS:-32}"

OVERWRITE_ARGS=()
if [[ "${OVERWRITE:-0}" == 1 ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi

echo "source=$SOURCE out=$OUT_ROOT version=$TEMPLATE_VERSION shards=$NUM_SHARDS workers=$WORKERS" \
    "overwrite=${OVERWRITE:-0} host=$(hostname)"
"$PYTHON" -m src.edit_regen.datagen.commands.build_templates build --source "$SOURCE" --out-root "$OUT_ROOT" \
    --num-shards "$NUM_SHARDS" --workers "$WORKERS" --template-version "$TEMPLATE_VERSION" "${OVERWRITE_ARGS[@]}"
"$PYTHON" -m src.edit_regen.datagen.commands.build_templates finalize --source "$SOURCE" --out-root "$OUT_ROOT"
if [[ "${CHECK:-1}" == 1 ]]; then
    "$PYTHON" -m src.edit_regen.datagen.commands.check_templates --source "$SOURCE" --out-root "$OUT_ROOT"
fi
