#!/usr/bin/env bash
#SBATCH --job-name=template_variants
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/datagen_template_variants-%j.out

# CPU only. Builds one training variant of the templates in one PII set for one source, then its manifest and its
# check. PII=old_pii is the 19 v1 types read from the v1 templates; PII=new_pii adds USERNAME, URL, OCCUPATION,
# EMPLOYER, GENERIC_ID, ACCOUNT_NUMBER and IBAN, read from v3. The output is <variant root>/<PII>/<SOURCE>.
# Submit from the repository root:
#
#   sbatch --export=ALL,VARIANT=multiperson,PII=old_pii,SOURCE=openpii \
#       bash_scripts/datagen/templates/build_template_variants.bash
#   sbatch --export=ALL,VARIANT=multiperson,PII=new_pii,SOURCE=privasis \
#       bash_scripts/datagen/templates/build_template_variants.bash
#
# IN_ROOT overrides the input root. LIMIT=<rows per shard> SHARDS=<file names> make a smoke run; pass OUT_ROOT so it
# does not land in the real root.
# Slurm does not create the log directory: mkdir -p outputs/logs before the first sbatch.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1

VARIANT="${VARIANT:?set VARIANT=multiperson}"
PII="${PII:?set PII=old_pii or new_pii}"
SOURCE="${SOURCE:?set SOURCE=openpii or privasis}"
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

echo "variant=$VARIANT pii=$PII source=$SOURCE in=${IN_ROOT:-default} out=${OUT_ROOT:-default}" \
    "workers=$WORKERS host=$(hostname)"
ARGS=(--variant "$VARIANT" --pii "$PII" --source "$SOURCE")
"$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants build "${ARGS[@]}" --workers "$WORKERS" \
    "${ROOT_ARGS[@]}" "${SMOKE_ARGS[@]}"
"$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants finalize "${ARGS[@]}" "${ROOT_ARGS[@]}"
"$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants check "${ARGS[@]}" --workers "$WORKERS" \
    "${ROOT_ARGS[@]}"
