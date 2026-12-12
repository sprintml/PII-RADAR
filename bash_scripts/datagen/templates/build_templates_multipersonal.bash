#!/usr/bin/env bash
#SBATCH --job-name=templates_multipersonal
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/datagen_templates_multipersonal-%j.out

# CPU only. Builds the multi-person templates that `preset=multiperson` trains on: the `multiperson` variant in the
# `old_pii` set (the 19 v1 types, rows that need 2+ profiles, order personas added), for OpenPII and Privasis-Zero,
# each then finalized and checked row by row against its input. Reads the v1 templates
# (/storage4/scronion/dataset_templates) and writes <OUT_ROOT>/old_pii/<source>, by default
# /storage4/scronion/dataset_templates_multiperson/old_pii, which the training caches read. Submit from the
# repository root:
#
#   sbatch bash_scripts/datagen/templates/build_templates_multipersonal.bash
#   sbatch --export=ALL,SOURCES=openpii,OUT_ROOT=<scratch root> bash_scripts/datagen/templates/build_templates_multipersonal.bash
#
# IN_ROOT reads another v1 build, e.g. the OUT_ROOT of build_templates_radar.bash. LIMIT=<rows per shard> and
# SHARDS=<file names> make a smoke run; pass OUT_ROOT so it does not land in the real root.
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

SOURCES="${SOURCES:-openpii privasis}"
WORKERS="${WORKERS:-32}"
ROOT_ARGS=()
if [[ -n "${IN_ROOT:-}" ]]; then
    ROOT_ARGS+=(--in-root "$IN_ROOT")
fi
if [[ -n "${OUT_ROOT:-}" ]]; then
    ROOT_ARGS+=(--out-root "$OUT_ROOT")
fi
SMOKE_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    SMOKE_ARGS+=(--limit-per-shard "$LIMIT")
fi
if [[ -n "${SHARDS:-}" ]]; then
    SMOKE_ARGS+=(--shards "$SHARDS")
fi
COMMAND=src.edit_regen.datagen.commands.build_template_variants

echo "sources=$SOURCES in=${IN_ROOT:-default} out=${OUT_ROOT:-default} workers=$WORKERS host=$(hostname)"
for source in $SOURCES; do
    echo "=== $source $(date -Is)"
    ARGS=(--variant multiperson --pii old_pii --source "$source")
    "$PYTHON" -m "$COMMAND" build "${ARGS[@]}" --workers "$WORKERS" "${ROOT_ARGS[@]}" "${SMOKE_ARGS[@]}"
    "$PYTHON" -m "$COMMAND" finalize "${ARGS[@]}" "${ROOT_ARGS[@]}"
    "$PYTHON" -m "$COMMAND" check "${ARGS[@]}" --workers "$WORKERS" "${ROOT_ARGS[@]}"
done
echo "=== done $(date -Is)"
