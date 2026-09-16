#!/usr/bin/env bash
# Train the autoregressive profile LM on CISPA. Absolute entrypoint: the
# container has no --container-workdir, so this cds to the repository itself.
#
#   ssh lllogin "cd <repo> && sbatch --nodes=4 --gres=gpu:2 --ntasks-per-node=1 \
#     bash_scripts/cispa_run.bash <abs>/bash_scripts/cispa_profile_lm_train.bash \
#     preset=profile_lm/smollm_135m"

set -euo pipefail

REPOSITORY_ROOT=/home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
cd "$REPOSITORY_ROOT"

export PYTHONPATH="$REPOSITORY_ROOT"
export WANDB_PROJECT=${WANDB_PROJECT:-edit_regen}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# The image's own venv; .venv/bin is a uv symlink into node-local storage and
# resolves on one node only. Fall back to PATH if the image lays it out
# differently, and say so rather than failing inside torchrun.
if [[ -z ${TORCHRUN_BIN:-} ]]; then
    if [[ -x /opt/venv/bin/torchrun ]]; then
        TORCHRUN_BIN=/opt/venv/bin/torchrun
    elif command -v torchrun >/dev/null 2>&1; then
        TORCHRUN_BIN=$(command -v torchrun)
    else
        echo "No torchrun in the container (/opt/venv/bin or PATH)." >&2
        exit 1
    fi
fi
export TORCHRUN_BIN
echo "Using torchrun: ${TORCHRUN_BIN}"

exec bash "$REPOSITORY_ROOT/bash_scripts/train.bash" "$@"
