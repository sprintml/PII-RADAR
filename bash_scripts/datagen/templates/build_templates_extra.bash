#!/usr/bin/env bash
#SBATCH --job-name=templates_extra
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/datagen_templates_extra-%j.out

# CPU only. The extra span-annotated sources (2026-10-10), end to end for one SOURCE: v3 templates into
# /storage4/scronion/dataset_templates_v3_extra, then both training variants (benchmaxing, multiperson) in both PII
# sets (old_pii, new_pii) into /storage4/scronion/dataset_templates_{benchmaxing,multiperson}_extra. Nothing under the
# OpenPII / Privasis roots is read or written. Submit from the repository root:
#
#   sbatch --export=ALL,SOURCE=gretel_finance bash_scripts/datagen/templates/build_templates_extra.bash
#   sbatch --export=ALL,SOURCE=privy bash_scripts/datagen/templates/build_templates_extra.bash

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1
# Both snapshots sit in their own cache on /storage4 (datagen.common.hf_data.EXTRA_HF_CACHE); never reach the hub here.
export HF_HUB_OFFLINE=1

SOURCE="${SOURCE:?set SOURCE=gretel_finance or privy}"
V3_ROOT="${V3_ROOT:-/storage4/scronion/dataset_templates_v3_extra}"
declare -A VARIANT_ROOT=(
    [benchmaxing]="${BENCHMAXING_ROOT:-/storage4/scronion/dataset_templates_benchmaxing_extra}"
    [multiperson]="${MULTIPERSON_ROOT:-/storage4/scronion/dataset_templates_multiperson_extra}"
)
NUM_SHARDS="${NUM_SHARDS:-16}"
WORKERS="${WORKERS:-16}"
echo "source=$SOURCE v3=$V3_ROOT shards=$NUM_SHARDS workers=$WORKERS host=$(hostname)"

if [[ "$SOURCE" == privy ]]; then
    "$PYTHON" -m src.edit_regen.datagen.commands.build_templates prepare-privy
fi
"$PYTHON" -m src.edit_regen.datagen.commands.build_templates build --source "$SOURCE" --out-root "$V3_ROOT" \
    --num-shards "$NUM_SHARDS" --workers "$WORKERS"
"$PYTHON" -m src.edit_regen.datagen.commands.build_templates finalize --source "$SOURCE" --out-root "$V3_ROOT"
"$PYTHON" -m src.edit_regen.datagen.commands.check_templates --source "$SOURCE" --out-root "$V3_ROOT"

for variant in benchmaxing multiperson; do
    for pii in old_pii new_pii; do
        ARGS=(--variant "$variant" --pii "$pii" --source "$SOURCE" --in-root "$V3_ROOT"
              --out-root "${VARIANT_ROOT[$variant]}")
        "$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants build "${ARGS[@]}" --workers "$WORKERS"
        "$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants finalize "${ARGS[@]}"
        "$PYTHON" -m src.edit_regen.datagen.commands.build_template_variants check "${ARGS[@]}" --workers "$WORKERS"
    done
done
echo "finished $SOURCE"
