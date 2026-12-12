#!/usr/bin/env bash
#SBATCH --job-name=story_controls
#SBATCH --partition=all
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/datagen_story_controls-%j.out

# CPU only. Rebuilds the control rewrites of the Long Stories (Short) stories that start from PII-RADAR's output
# (pii_masker's nemotron_english.regen_new_better.jsonl): Presidio's type-confusion table, the seven replacement controls
# (build_story_replacement_controls) and the two random-miss controls (build_story_random_miss_controls).
# Submit from the repository root:
#
#   sbatch bash_scripts/datagen/stories/build_story_controls.bash
#   sbatch --export=ALL,VARIANTS="faker mixed_profiles",MISS_VARIANTS= bash_scripts/datagen/stories/build_story_controls.bash
#
# Inputs are read from STORIES_DIR (default pii_masker's data/scrubbed/external: PII-RADAR's file and, for the
# presidio_type_errors variant, presidio_t07's) and STORY_PROFILES (the profiles the stories were filled from); both
# keep pii_masker's names for the corpus (nemotron_english.*).
# Outputs go to OUT_ROOT (default data/datagen/stories/scrubbed under this repo):
#   $OUT_ROOT/long_stories_english.<tag>.jsonl, and $OUT_ROOT/scrubber_type_confusion/presidio_t07/ for the table.
# A control file that already exists is refused; delete it to rebuild. PYTHON overrides the interpreter.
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
export MPLBACKEND=Agg

PM_DATA=/home/bartekmarek/projects/pii_masker/data
STORIES_DIR="${STORIES_DIR:-$PM_DATA/scrubbed/external}"
STORY_PROFILES="${STORY_PROFILES:-$PM_DATA/profiles/nemotron_english.jsonl}"
OUT_ROOT="${OUT_ROOT:-data/datagen/stories/scrubbed}"
CONFUSION_DIR="$OUT_ROOT/scrubber_type_confusion"
VARIANTS="${VARIANTS-faker mixed_profiles consistent_profiles faker_profiles faker_profiles_work_email faker_profiles_random_work_email presidio_type_errors}"
MISS_VARIANTS="${MISS_VARIANTS-faker mixed_profiles}"

echo "stories=$STORIES_DIR profiles=$STORY_PROFILES out=$OUT_ROOT host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "replacement variants: ${VARIANTS:-none}; random-miss variants: ${MISS_VARIANTS:-none}"

# scrubber_type_confusion reads its stories from the module's STORIES_DIR (pii_masker's data/scrubbed/external).
if [[ " $VARIANTS " == *" presidio_type_errors "* ]]; then
    "$PYTHON" -m src.edit_regen.datagen.commands.scrubber_type_confusion --scrubber presidio_t07 \
        --output-dir "$CONFUSION_DIR"
fi
for variant in $VARIANTS; do
    "$PYTHON" -m src.edit_regen.datagen.commands.build_story_replacement_controls --variant "$variant" \
        --stories-dir "$STORIES_DIR" --out-dir "$OUT_ROOT" --story-profiles "$STORY_PROFILES" \
        --confusion-dir "$CONFUSION_DIR"
done
for variant in $MISS_VARIANTS; do
    "$PYTHON" -m src.edit_regen.datagen.commands.build_story_random_miss_controls --variant "$variant" \
        --stories-dir "$STORIES_DIR" --out-dir "$OUT_ROOT" --story-profiles "$STORY_PROFILES"
done
echo "finished build_story_controls"
