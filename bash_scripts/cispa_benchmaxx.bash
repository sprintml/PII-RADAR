#!/usr/bin/env bash
# Submit the `benchmaxx` mixture on CISPA: its two template caches on CPU, then
# `preset=regen/benchmaxx` training once both have built. The training job
# waits on the caches through `--dependency=afterok`, and is laid out like the
# ablation runs (`cispa_ablation_runs.bash`, `node2`). It trains the full
# schedule; `STOP_AT_STEP=<n>` ends it early with that schedule kept, as the
# 7810-step ablations do. `GPUS=<n>` (default 2) sets the GPUs on its one node;
# the global batch stays 128 through accumulation.
#
# The caches read the v2 corpora, copied from storage1's
# /storage4/scronion/dataset_{templates,training}_v2 into
# data/sources/dataset_{templates,training}_v2 (parquet only):
#   openpii_privasis_multilingual_benchmaxx                (the 30-language mixture)
#   openpii_privasis_multilingual_benchmaxx_ip_n100000     (its 100k IP top-up)
# A directory that already exists is refused by the build, never overwritten.
# `--skip-caches` submits the training run alone, once they exist.
# Run it from the az6 checkout:
#
#   ssh lllogin "cd /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train && \
#       bash bash_scripts/cispa_benchmaxx.bash [--dry-run] [--skip-caches]"

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

GPUS=${GPUS:-2}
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

SOURCES="$REPOSITORY_ROOT/data/sources"
CACHE=(
    --mixture benchmaxx --language all
    --templates-root "$SOURCES/dataset_templates_v2"
    --profile-root "$SOURCES/dataset_training_v2"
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
    mixture=$(submit "${CPU[@]}" --job-name=tmpl_benchmaxx --cpus-per-task=128 \
        bash_scripts/cispa_run.bash "$ENTRYPOINT" --workers 128 "${CACHE[@]}")
    echo "tmpl_benchmaxx: job $mixture"
    top_up=$(submit "${CPU[@]}" --job-name=tmpl_benchmaxx_ip --cpus-per-task=32 \
        bash_scripts/cispa_run.bash "$ENTRYPOINT" --workers 32 "${CACHE[@]}" \
        --insert-ip --sample-documents 100000)
    echo "tmpl_benchmaxx_ip: job $top_up"
    dependency=(--dependency="afterok:${mixture}:${top_up}" --kill-on-invalid-dep=yes)
fi

run=$(submit sbatch --parsable --job-name=benchmaxx "${dependency[@]}" \
    --partition=xe8545,gpu --nodes=1 --gres="gpu:${GPUS}" --cpus-per-task=$((8 * GPUS)) --time=2-00:00:00 \
    --output="logs/%x-%j.out" \
    bash_scripts/cispa_run.bash "$REPOSITORY_ROOT/bash_scripts/train.bash" \
    "preset=regen/benchmaxx" ${STOP[@]+"${STOP[@]}"})
echo "benchmaxx: job $run"
