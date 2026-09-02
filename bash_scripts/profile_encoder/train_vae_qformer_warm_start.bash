#!/usr/bin/env bash

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)

VAE_KL_WARMUP_RATIO=${VAE_KL_WARMUP_RATIO:-0.1}

exec bash "$REPOSITORY_ROOT/bash_scripts/profile_encoder/train.bash" \
    stack=profile_reconstruction_vae_modernbert_qformer_warm_start \
    experiment_name=profile_reconstruction_vae_modernbert_qformer_k4_warm_start \
    recipe.vae_kl_warmup_ratio="$VAE_KL_WARMUP_RATIO" \
    +recipe.resume_from_checkpoint=true \
    "$@"
