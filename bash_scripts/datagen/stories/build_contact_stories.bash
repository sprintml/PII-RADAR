#!/usr/bin/env bash
#SBATCH --job-name=contact_stories
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=outputs/logs/datagen_contact_stories-%j.out

# CPU only. Builds one of the other 25k contact-profile sets and fills all_stories.txt from it, cycling the
# templates (as data/ours/external/{openpii,privasis}_{english,non_english}.json and mockaroo_world.json were built).
# Long Stories (Short) has its own script (build_long_stories.bash). Submit from the repository root:
#
#   sbatch --export=ALL,SOURCE=openpii,GROUP=english bash_scripts/datagen/stories/build_contact_stories.bash
#   sbatch --export=ALL,SOURCE=privasis,GROUP=non_english bash_scripts/datagen/stories/build_contact_stories.bash
#   sbatch --export=ALL,SOURCE=mockaroo bash_scripts/datagen/stories/build_contact_stories.bash
#
# openpii/privasis read pii_masker's OpenPII attribute pools and its memoized contact pools (data/src/) and, for
# privasis, its Privasis-Zero 60k sample (data/privasis/); mockaroo draws from MOCKAROO_ROOT. Outputs go to OUT_ROOT
# (default data/datagen/stories under this repo): profiles/<source>_<group>.jsonl and ours/<source>_<group>.json.
# PYTHON overrides the interpreter.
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

SOURCE="${SOURCE:?set SOURCE=openpii, privasis or mockaroo}"
OUT_ROOT="${OUT_ROOT:-data/datagen/stories}"
STORIES="${STORIES:-/home/bartekmarek/projects/pii_masker/data/ours/all_stories.txt}"
MOCKAROO_ROOT="${MOCKAROO_ROOT:-/storage4/scronion/dataset_training/mockaroo_profiles}"

echo "source=$SOURCE group=${GROUP:-} out=$OUT_ROOT host=$(hostname) job=${SLURM_JOB_ID:-none}"
if [[ "$SOURCE" == mockaroo ]]; then
    GROUP="${GROUP:-world}"
    "$PYTHON" -m src.edit_regen.datagen.commands.build_mockaroo_contact_profiles --root "$MOCKAROO_ROOT" \
        --group "$GROUP" --seed 0 --out-dir "$OUT_ROOT/profiles"
else
    GROUP="${GROUP:?set GROUP=english or non_english}"
    "$PYTHON" -m src.edit_regen.datagen.commands.build_contact_profiles --source "$SOURCE" --group "$GROUP" \
        --seed 0 --out-dir "$OUT_ROOT/profiles"
fi
NAME="${SOURCE}_${GROUP}"
"$PYTHON" -m src.edit_regen.datagen.commands.validate contact-profiles "$OUT_ROOT/profiles/$NAME.jsonl"
"$PYTHON" -m src.edit_regen.datagen.commands.fill_stories --stories "$STORIES" \
    --profiles "$OUT_ROOT/profiles/$NAME.jsonl" --output "$OUT_ROOT/ours/$NAME.json"
echo "finished build_contact_stories $NAME"
