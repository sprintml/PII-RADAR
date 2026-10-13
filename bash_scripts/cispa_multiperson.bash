#!/usr/bin/env bash
# Submit `preset=regen/multiperson` on CISPA: its two template caches on CPU,
# then training once both have built. The training job waits on the caches
# through `--dependency=afterok`, laid out like the benchmaxx run. It trains
# the full schedule; `STOP_AT_STEP=<n>` ends it early with that schedule kept.
# `GPUS=<n>` (default 4) sets the GPUs on its one node; the global batch stays
# 128 through accumulation. The four-profile prefix is about 920 tokens against
# one profile's 230, so a row is ~1.9x ip_regen_lora's (~1,500 tokens against
# ~800): benchmaxx took 19 h on 4 A100s, hence 4 GPUs and a 3-day limit.
#
# The caches read the v1 templates in data/sources/dataset_templates and, for
# the rows that need two or more profiles, the multiperson templates copied
# from storage1's /storage4/scronion/dataset_templates_multiperson/old_pii into
# data/sources/dataset_templates_multiperson/old_pii (parquet and manifests):
#   openpii_privasis_multilingual_v7_persons_profiles4              (the mixture)
#   openpii_privasis_multilingual_v7_persons_profiles4_ip_n100000   (its IP top-up)
# A directory that already exists is refused by the build, never overwritten.
# `--skip-caches` submits the training run alone, once they exist.
# Run it from the az6 checkout:
#
#   ssh lllogin "cd /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train && \
#       bash bash_scripts/cispa_multiperson.bash [--dry-run] [--skip-caches]"

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

GPUS=${GPUS:-4}
STOP=()
if [[ -n ${STOP_AT_STEP:-} ]]; then
    STOP=("+trainer.stop_at_step=${STOP_AT_STEP}")
fi
DRY_RUN=0
SKIP_CACHES=0
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=1 ;;
        --skip-caches) SKIP_CACHES=1 ;;
        *) echo "Usage: bash $0 [--dry-run] [--skip-caches]" >&2; exit 2 ;;
    esac
done

submit() {
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '%q ' "$@" >&2
        echo >&2
        echo "DRYRUN"
    else
        "$@"
    fi
}

CACHE=(
    --language all --prefix-profiles 4
    --persons-root "$REPOSITORY_ROOT/data/sources/dataset_templates_multiperson/old_pii"
)
# CPU-only on wdr: --gres=none, and NVIDIA_VISIBLE_DEVICES=void so enroot's
# GPU hook does not abort the container on a node with no driver.
CPU=(
    sbatch --parsable --partition=wdr,xe8545 --nodes=1 --ntasks=1 --gres=none
    --export=ALL,NVIDIA_VISIBLE_DEVICES=void --time=12:00:00
    --output=slurm/logs/%x-%j.out --error=slurm/logs/%x-%j.err
)
ENTRYPOINT="$REPOSITORY_ROOT/bash_scripts/cispa_template_cache.bash"

mkdir -p slurm/logs logs
dependency=()
if [[ $SKIP_CACHES -eq 0 ]]; then
    mixture=$(submit "${CPU[@]}" --job-name=tmpl_multiperson --cpus-per-task=128 \
        bash_scripts/cispa_run.bash "$ENTRYPOINT" --workers 128 "${CACHE[@]}")
    echo "tmpl_multiperson: job $mixture"
    top_up=$(submit "${CPU[@]}" --job-name=tmpl_multiperson_ip --cpus-per-task=32 \
        bash_scripts/cispa_run.bash "$ENTRYPOINT" --workers 32 "${CACHE[@]}" \
        --insert-ip --sample-documents 100000)
    echo "tmpl_multiperson_ip: job $top_up"
    dependency=(--dependency="afterok:${mixture}:${top_up}" --kill-on-invalid-dep=yes)
fi

run=$(submit sbatch --parsable --job-name=multiperson "${dependency[@]}" \
    --partition=xe8545,gpu --nodes=1 --gres="gpu:${GPUS}" --cpus-per-task=$((8 * GPUS)) --time=3-00:00:00 \
    --output="logs/%x-%j.out" \
    bash_scripts/cispa_run.bash "$REPOSITORY_ROOT/bash_scripts/train.bash" \
    "preset=regen/multiperson" ${STOP[@]+"${STOP[@]}"})
echo "multiperson: job $run"
