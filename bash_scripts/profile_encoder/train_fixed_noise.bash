#!/usr/bin/env bash

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)

FIXED_NOISE_SCALE=${FIXED_NOISE_SCALE:-0.03}
FIXED_NOISE_RAMP_STEPS=${FIXED_NOISE_RAMP_STEPS:-284}

exec bash "$REPOSITORY_ROOT/bash_scripts/profile_encoder/train.bash" \
    preset=profile_reconstruction/fixed_noise \
    experiment_name=modernbert_pretrained_qwen_bidi_lora_fixed_noise_10ep \
    trainer.fixed_noise_scale="$FIXED_NOISE_SCALE" \
    trainer.fixed_noise_ramp_steps="$FIXED_NOISE_RAMP_STEPS" \
    "$@"
