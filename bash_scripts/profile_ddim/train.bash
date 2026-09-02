#!/usr/bin/env bash

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "This GPU training script must be launched through Slurm." >&2
    echo "Use: sbatch bash_scripts/cispa_run.bash bash_scripts/profile_ddim/train.bash [Hydra overrides...]" >&2
    exit 2
fi

cd "$REPOSITORY_ROOT"

# The shared launcher owns torchrun/Slurm setup. Arguments appended by the
# caller are forwarded as Hydra overrides and therefore can replace defaults.
exec bash "$REPOSITORY_ROOT/bash_scripts/regen/train.bash" \
    preset=vae_profile_ddim \
    "$@"
