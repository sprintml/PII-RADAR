#!/usr/bin/env bash
# Smoke test of the 15 PII-RADAR ablation exports (`PII-RADAR-abl_<variant>`, tags `radar_abl_<variant>`) before the
# benchmark array. It first fetches the stock Qwen/Qwen3-4B decoder that `abl_qwen3_4b` loads under its LoRA (the
# array runs offline and nothing had cached it), then scrubs the first DOCUMENTS rows of nemotron_test with every
# export and checks each output: every row written with a gate and a ledger, at least one row rewritten, and the
# profile column present exactly when the export is profile-conditioned (`abl_unconditioned` takes no profile).
# Any failure exits non-zero, so the array can wait on it. From the repository root:
#
#   sbatch bash_scripts/detection_bench/smoke_radar_ablations.sbatch
#   sbatch --dependency=afterok:<smoke id> bash_scripts/detection_bench/run_radar_ablations.sbatch
#
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=radar_abl_smoke
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/radar_abl_smoke_%j.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
# Where `python -m src.radar.hub.export --revision abl_<variant>` writes each ablation.
EXPORTS="outputs/hub"
QWEN3_4B_REVISION="1cfa9a7208912126459214e8b04321603b3df60c"
DOCUMENTS="${DOCUMENTS:-32}"
# The smoke outputs and the arrow cache go to a scratch directory of their own.
SMOKE_DIR="${SMOKE_DIR:-$REPOSITORY_ROOT/outputs/detection_bench/tmp/radar_abl_smoke_${SLURM_JOB_ID:-local}}"
mkdir -p "$SMOKE_DIR"

export HF_DATASETS_CACHE="$SMOKE_DIR/hf_datasets"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "$(date +%F_%T) host=$(hostname) job=${SLURM_JOB_ID:-local} smoke_dir=$SMOKE_DIR"
nvidia-smi -L || exit 1

# `cached_file(base_model, revision=base_model_revision)` finds the snapshot by its commit offline afterwards.
if ! HF_HUB_OFFLINE=0 "$PYTHON_BIN" -c "
import sys
from huggingface_hub import snapshot_download
print('Qwen/Qwen3-4B at', snapshot_download('Qwen/Qwen3-4B', revision=sys.argv[1]), flush=True)
" "$QWEN3_4B_REVISION"; then
    echo "ERROR: could not fetch Qwen/Qwen3-4B@$QWEN3_4B_REVISION"
    exit 1
fi
export HF_HUB_OFFLINE=1

head -n "$DOCUMENTS" data/detection_bench/benchmarks/nemotron_test/documents.jsonl > "$SMOKE_DIR/documents.jsonl"
VARIANTS=($("$PYTHON_BIN" -c "from src.detection_bench.common.scrubber_names import RADAR_ABLATIONS as v; print(*v)"))
echo "variants (${#VARIANTS[@]}): ${VARIANTS[*]}"

failed=()
for variant in "${VARIANTS[@]}"; do
    model="$EXPORTS/PII-RADAR-abl_$variant"
    out="$SMOKE_DIR/documents.radar_abl_$variant.jsonl"
    log="$SMOKE_DIR/$variant.log"
    started=$SECONDS
    if "$PYTHON_BIN" -m src.detection_bench.commands.run_scrub --input "$SMOKE_DIR/documents.jsonl" --detector radar \
        --model "$model" --output "$out" --device cuda:0 --batch-size 8 --keep-all --in-memory > "$log" 2>&1 \
        && "$PYTHON_BIN" - "$model" "$out" "$DOCUMENTS" <<'PY'
import json
import sys
from pathlib import Path

model_dir, output, expected = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
conditioned = json.loads((model_dir / "config.json").read_text())["profile_conditioned"]
rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
problems = [] if len(rows) == expected else [f"{len(rows)} rows, expected {expected}"]
for column in ("scrubbed_text", "radar_copy_probabilities", "radar_replacements"):
    missing = sum(column not in row for row in rows)
    if missing:
        problems.append(f"{missing} rows without {column}")
with_profiles = sum("radar_profiles" in row for row in rows)
if with_profiles != (len(rows) if conditioned else 0):
    problems.append(f"{with_profiles} of {len(rows)} rows carry radar_profiles, conditioned={conditioned}")
rewritten = sum(row.get("scrubbed_text") != row["text"] for row in rows)
edits = sum(len(json.loads(row.get("radar_replacements", "[]"))) for row in rows)
if not rewritten:
    problems.append("no row rewritten")
print(f"{model_dir.name}: conditioned={conditioned} rows={len(rows)} rewritten={rewritten} edits={edits}")
sys.exit("; ".join(problems) if problems else 0)
PY
    then
        echo "$(date +%F_%T) ok $variant in $(( SECONDS - started ))s"
    else
        echo "$(date +%F_%T) FAILED $variant in $(( SECONDS - started ))s, see $log"
        tail -n 25 "$log"
        failed+=("$variant")
    fi
done

rm -rf "$HF_DATASETS_CACHE"
if (( ${#failed[@]} )); then
    echo "$(date +%F_%T) smoke FAILED for ${#failed[@]} of ${#VARIANTS[@]}: ${failed[*]}"
    exit 1
fi
echo "$(date +%F_%T) smoke passed for all ${#VARIANTS[@]} exports"
