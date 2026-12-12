#!/usr/bin/env bash

# Copy the inputs of the Long Stories (Short) splits into the repository (CPU only, ~6 GB).
#
#   bash bash_scripts/leakage/data/fetch_inputs.bash            # inputs to rebuild the splits
#   SPLITS=1 bash bash_scripts/leakage/data/fetch_inputs.bash   # also the source repo's built splits
#
# Writes, relative to the repository root (roots: ../training/common.bash):
#   data/leakage/long_stories_short/scrubbed/long_stories_english.json        unscrubbed stories (+ templates)
#   data/leakage/long_stories_short/scrubbed/long_stories_english.<s>.jsonl   scrubber outputs
#   data/leakage/long_stories_short/profiles.json                             story profiles (paths.PROFILES_PATH)
#   data/leakage/dclm.jsonl                                                   dclm_100k (Appx. F.5)
#   outputs/leakage/splits/<treatment>/...                                    with SPLITS=1
# The inputs stay under data/leakage/: they are copied in, not produced by the
# pipeline, whose outputs (the splits among them) all go to outputs/leakage/.
# The sources spell the corpus nemotron (nemotron_english.*); the copies are renamed to
# long_stories_english.*, the names src/edit_regen/leakage/data/treatments.py reads.
# Existing files are kept (cp -n). Override the sources with the variables below.

set -euo pipefail

SOURCE_REPO=${SOURCE_REPO:-/storage1/antoni/multimodal_memorization}
# The source repo's copy of the scrubber outputs (identical to pii_masker's for these files).
REWRITTEN=${REWRITTEN:-$SOURCE_REPO/nemotron/rewritten}
# pii_masker's scrubber outputs: Privasis masked twins (scripts/mask_rewriter_edits.py) and PII-RADAR.
PII_MASKER_SCRUBBED=${PII_MASKER_SCRUBBED:-/data3/bartekmarek/pii_masker/data/scrubbed/external}
# Appx. C.8 replacement ablations (pii_masker build_story_replacement_controls outputs).
C8_DIR=${C8_DIR:-/storage4/multimodal_memorization/ReGen/iclr_rebuttal}
PROFILES=${PROFILES:-/storage4/scronion/profiles/nemotron.json}
DCLM=${DCLM:-$SOURCE_REPO/data/dclm.jsonl}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck source=../training/common.bash
source bash_scripts/leakage/training/common.bash
DATA=$LEAKAGE_INPUT_ROOT/long_stories_short
mkdir -p "$DATA/scrubbed"

copy() {  # copy SRC DST, keeping an existing DST
    [[ -f $1 ]] || { echo "missing input: $1" >&2; exit 1; }
    cp -n "$1" "$2"
    echo "$1 -> $2"
}

copy "$REWRITTEN/nemotron_english.json" "$DATA/scrubbed/long_stories_english.json"
for scrubber in presidio_t07 piiranha privacy_filter openpipe openpipe_regen \
                privasis_cleaner privasis_cleaner_4b anonymizer_4b; do
    copy "$REWRITTEN/nemotron_english.$scrubber.jsonl" "$DATA/scrubbed/long_stories_english.$scrubber.jsonl"
done
for scrubber in privasis_cleaner_masked privasis_cleaner_4b_masked regen_new_better; do
    copy "$PII_MASKER_SCRUBBED/nemotron_english.$scrubber.jsonl" "$DATA/scrubbed/long_stories_english.$scrubber.jsonl"
done
for variant in consistent_replace presidio_type_errors mixed_replace faker_replace \
               faker_profiles_incons_mail faker_profiles_work_email_incons_mail \
               faker_better_profiles faker_better_profiles_with_company_emails; do
    copy "$C8_DIR/nemotron_english.regen_new_better_$variant.jsonl" \
        "$DATA/scrubbed/long_stories_english.regen_new_better_$variant.jsonl"
done
copy "$PROFILES" "$DATA/profiles.json"
copy "$DCLM" "$LEAKAGE_INPUT_ROOT/dclm.jsonl"

if [[ -n ${SPLITS:-} ]]; then
    # The built splits the paper's models were trained on; build_splits.bash reproduces them.
    # Only the registered treatments (build_splits --list), not the source's exploratory ones.
    PYTHON=${PYTHON:-python}
    [[ -x .venv/bin/python ]] && PYTHON=.venv/bin/python
    for name in $("$PYTHON" -m src.edit_regen.leakage.data.build_splits --list | awk '{print $1}'); do
        dir=$SOURCE_REPO/nemotron/$name
        [[ -d $dir ]] || { echo "no source split for $name" >&2; continue; }
        mkdir -p "$LEAKAGE_SPLITS_ROOT/$name"
        cp -n "$dir"/*.json "$LEAKAGE_SPLITS_ROOT/$name/"
        echo "$dir -> $LEAKAGE_SPLITS_ROOT/$name/"
    done
fi
