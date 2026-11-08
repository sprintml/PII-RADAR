#!/usr/bin/env bash
# Submit the template-cache builds the `regen/ablation/*` presets need on
# CISPA, where the factor-10 mixture `ip_regen_lora` trains on lives: the
# 30-language mixture and the 100k IP-inserted templates, each at 3 and 5 CTC
# frames per source token (`preset=regen/ablation/frames3` and `frames5`).
# Nothing else needs a build: the left-to-right CE target needs no more frames
# than its CTC one, the unconditioned run reads the factor-10 rows with their
# profile prefix cut off, Qwen3-4B shares Qwen3-0.6B's tokenizer, and frames30
# and frames100 train on the factor-10 rows, which fit any larger factor.
#
# It only submits -- four CPU jobs through `cispa_template_cache.bash`, each
# naming its own directory under data/profile_conditioned_templates
# (`openpii_privasis_multilingual_v7_upsample3`,
# `openpii_privasis_multilingual_v7_upsample3_ip_n100000`, and the same at 5).
# Same seed and the same per-document draws as the factor-10 builds, so each is
# its factor-10 twin minus the documents some replacement no longer fits. A
# directory that already exists is refused by the build, never overwritten.
# Run it from the az6 checkout, after pulling the commit that adds these tasks:
#
#   ssh lllogin "cd /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train && \
#       bash bash_scripts/cispa_ablation_caches.bash"
#
# `--dry-run` prints the sbatch commands instead of submitting them. Accept a
# finished cache with `cispa_check_template_cache.bash <cache>`; its
# `replacement_too_long` row fails by construction at these factors, since
# dropping those documents is what the factor does, and the rows that matter
# are the mixture ones.

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash $0 [--dry-run]" >&2
    exit 2
fi

# CPU-only on wdr: --gres=none, and NVIDIA_VISIBLE_DEVICES=void so enroot's
# GPU hook does not abort the container on a node with no driver.
SBATCH=(
    sbatch --parsable --partition=wdr,xe8545 --nodes=1 --ntasks=1 --gres=none
    --export=ALL,NVIDIA_VISIBLE_DEVICES=void --time=12:00:00
    --output=slurm/logs/%x-%j.out --error=slurm/logs/%x-%j.err
)
ENTRYPOINT="$REPOSITORY_ROOT/bash_scripts/cispa_template_cache.bash"

submit() {
    local name=$1 cpus=$2
    shift 2
    local command=(
        "${SBATCH[@]}" --job-name="$name" --cpus-per-task="$cpus"
        bash_scripts/cispa_run.bash "$ENTRYPOINT" --workers "$cpus" "$@"
    )
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '%q ' "${command[@]}"
        echo
    else
        echo "$name: job $("${command[@]}")"
    fi
}

mkdir -p slurm/logs
for factor in 3 5; do
    submit "tmpl_mult_f${factor}" 128 --language all --upsample-factor "$factor"
    submit "tmpl_ip_f${factor}" 32 --language all --insert-ip --sample-documents 100000 \
        --upsample-factor "$factor"
done
