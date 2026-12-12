#!/usr/bin/env bash
#SBATCH --job-name=regen_pool
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

# CPU only. Builds ReGen's Qwen-tokenized profile pool over the 27 benchmaxx fields from the v2 training view, then
# checks it against the 21-field v1 pool. Submit from the repo root with the project environment active:
#
#   OUTPUT=data/regen_profile_pools/10M_profiles_rendered_benchmaxx_qwen3_0.6B \
#       sbatch bash_scripts/datagen/profiles/build_regen_profile_pool.sbatch
#   MAX_RECORDS=2000 OUTPUT=/tmp/pool_smoke sbatch bash_scripts/datagen/profiles/build_regen_profile_pool.sbatch
#
# Adapted from pii_masker's slurms/build_regen_profile_pool.sbatch.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

export HF_HOME="${HF_HOME:-/storage3/huggingface}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

OUTPUT="${OUTPUT:?set OUTPUT to the cache directory to write}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-32}}"
EXTRA=()
if [[ -n "${MAX_RECORDS:-}" ]]; then
    # A smoke build holds out a few rows, not the full build's 50,000.
    EXTRA+=(--max-records-per-subset "$MAX_RECORDS" --validation-size "${VALIDATION_SIZE:-100}")
fi

echo "$(date +%F_%T) host=$(hostname) job=${SLURM_JOB_ID:-local} output=$OUTPUT workers=$WORKERS ${EXTRA[*]+${EXTRA[*]}}"
python -m src.edit_regen.datagen.commands.build_regen_profile_pool \
    --output "$OUTPUT" --workers "$WORKERS" --verify ${EXTRA[@]+"${EXTRA[@]}"}
echo "$(date +%F_%T) done"
du -sh "$OUTPUT"
