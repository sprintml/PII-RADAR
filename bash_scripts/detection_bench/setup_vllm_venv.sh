#!/usr/bin/env bash
# Build the separate vLLM interpreter used by the anonymizer, Privasis and OpenPipe scrubbers, at
# .venv-vllm in the repository root, where the vLLM launchers in this directory look for it:
#
#   bash bash_scripts/detection_bench/setup_vllm_venv.sh
#
# The project venv pins its own torch (pyproject.toml) and does not host vLLM. vLLM 0.19.x is the newest
# release still built against CUDA 12 (0.20+ pins torch cu13, which needs driver >= 580; the sprint nodes run
# driver 555 / CUDA 12.5). Only run_scrub's direct imports are added on top: typer, datasets, dotenv.
# torch and transformers arrive as vLLM dependencies.
set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
PROJECT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)
VENV="$PROJECT/.venv-vllm"
VLLM_VERSION="${VLLM_VERSION:-0.19.1}"

if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv "$VENV" --python 3.12
fi
uv pip install --python "$VENV/bin/python" \
    "vllm==$VLLM_VERSION" \
    "datasets>=3.0" \
    "typer>=0.9" \
    "python-dotenv>=1.0"
# OpenPipe's redactor runs its two 1B checkpoints as vLLM engines from here too. `pii-redact` pins nothing
# newer than what vLLM already brought, but it is installed without dependencies so it cannot move torch.
uv pip install --python "$VENV/bin/python" "faker>=8.0.0"
uv pip install --python "$VENV/bin/python" --no-deps "pii-redact==0.1.0"

"$VENV/bin/python" - <<'PY'
import torch, transformers, vllm
print(f"vllm {vllm.__version__} torch {torch.__version__} transformers {transformers.__version__}")
print("cuda available:", torch.cuda.is_available())
PY
echo "venv ready: $VENV"
