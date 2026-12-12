#!/usr/bin/env bash
#SBATCH --job-name=long_stories
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/datagen_long_stories-%j.out

# CPU only. Rebuilds the "Long Stories (Short)" source corpus of the leakage and extraction evaluations: its 25k
# contact profiles (name, e-mail, phone from nvidia/Nemotron-PII; Faker cards; ai4privacy 300k IPs), then one
# story per unique template of all_stories.txt filled from them (22,646 stories). Submit from the repository root:
#
#   sbatch bash_scripts/datagen/stories/build_long_stories.bash
#   sbatch --export=ALL,OUT_ROOT=/tmp/long_stories,REHARVEST=1 bash_scripts/datagen/stories/build_long_stories.bash
#
# Outputs go to OUT_ROOT (default data/datagen/stories, under this repo), never over the originals, and are compared
# byte for byte with the files the evaluations read (which keep the corpus's old name, nemotron):
#   $OUT_ROOT/profiles/long_stories_english.json  vs /storage4/scronion/profiles/nemotron.json
#   $OUT_ROOT/ours/long_stories_english.json      vs /storage4/scronion/ours/nemotron_english.json
# The harvested Nemotron/300k pools are read from pii_masker's memo (data/src/nemotron_profile_pools.json); REHARVEST=1
# harvests them again from the Hugging Face cache into $OUT_ROOT/src/ instead (both datasets must already be in
# HF_HOME: the job runs offline). STORIES overrides the template file. PYTHON overrides the interpreter.
# Adapted from pii_masker's slurms/build_nemotron_profiles.sbatch (its unit-test step is not ported).
# Slurm does not create the log directory: mkdir -p outputs/logs before the first sbatch.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d src/edit_regen/datagen ]]; then
    echo "Submit from the regen_train repository root." >&2
    exit 2
fi
mkdir -p outputs/logs
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/storage3/huggingface}"
export HF_HUB_OFFLINE=1

OUT_ROOT="${OUT_ROOT:-data/datagen/stories}"
STORIES="${STORIES:-/home/bartekmarek/projects/pii_masker/data/ours/all_stories.txt}"
REFERENCE_PROFILES="${REFERENCE_PROFILES:-/storage4/scronion/profiles/nemotron.json}"
REFERENCE_STORIES="${REFERENCE_STORIES:-/storage4/scronion/ours/nemotron_english.json}"

POOL_ARGS=()
if [[ "${REHARVEST:-0}" == 1 ]]; then
    POOL_ARGS=(--pool-cache-path "$OUT_ROOT/src/nemotron_profile_pools.json")
fi

echo "out=$OUT_ROOT stories=$STORIES reharvest=${REHARVEST:-0} host=$(hostname) job=${SLURM_JOB_ID:-none}"
"$PYTHON" -m src.edit_regen.datagen.commands.build_nemotron_contact_profiles --seed 0 --n 25000 \
    --out-dir "$OUT_ROOT/profiles" "${POOL_ARGS[@]}"
"$PYTHON" -m src.edit_regen.datagen.commands.validate contact-profiles "$OUT_ROOT/profiles/long_stories_english.jsonl"
"$PYTHON" -m src.edit_regen.datagen.commands.fill_stories --stories "$STORIES" \
    --profiles "$OUT_ROOT/profiles/long_stories_english.jsonl" --output "$OUT_ROOT/ours/long_stories_english.json" \
    --unique-templates

for pair in "$OUT_ROOT/profiles/long_stories_english.json:$REFERENCE_PROFILES" \
    "$OUT_ROOT/ours/long_stories_english.json:$REFERENCE_STORIES"; do
    built="${pair%%:*}" reference="${pair#*:}"
    if cmp -s "$built" "$reference"; then
        echo "identical: $built == $reference"
    else
        echo "DIFFERS: $built != $reference"
    fi
done
echo "finished build_long_stories"
