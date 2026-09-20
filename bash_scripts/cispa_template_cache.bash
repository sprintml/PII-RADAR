#!/usr/bin/env bash
# Build a template-profile cache on CISPA. Absolute entrypoint, as above; the
# template and profile corpora live under data/sources, copied from the
# storage1 box where they are /storage4/scronion/dataset_{templates,training}.
#
# CPU only. Submit it with, e.g.:
#   sbatch --partition=wdr,xe8545 --nodes=1 --ntasks=1 --cpus-per-task=128 \
#          --gres=none --time=2-00:00:00 --job-name=tmpl_v6 \
#          bash_scripts/cispa_run.bash \
#          /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train/bash_scripts/cispa_template_cache.bash \
#          --workers 128 --language all
#
# Add the AI4Privacy-300k corpus (its shards under data/sources/dataset_templates/
# ai4privacy, written by bash_scripts/regen/templatize_ai4privacy.bash) with
#          --workers 128 --language all --source openpii --source privasis --source ai4privacy
#
# The build names its own directory from the options that differ from the
# defaults, so `--output` is only needed to put a cache somewhere else.
#
# It needs no 10M pool cache: the profiles are drawn from the raw pool under
# --profile-root and split here. Pass `--profile-cache <dir>` only to pair the
# build with one, which checks the two hold out the same profiles -- what a
# model that reads both corpora wants, and nothing trained on a template cache
# does.

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

exec /opt/venv/bin/python -m src.edit_regen.data.commands.precompute_template_profiles \
    --templates-root "$REPOSITORY_ROOT/data/sources/dataset_templates" \
    --profile-root "$REPOSITORY_ROOT/data/sources/dataset_training" \
    "$@"
