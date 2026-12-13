#!/usr/bin/env bash
# Smoke test of one PII-RADAR revision export (`PII-RADAR-<REVISION>`) before its benchmark array: scrubs the first
# DOCUMENTS rows of each of the seven benchmarks in one process and checks the output -- every row written with a gate
# and a ledger, at least one row rewritten, and the profile column present exactly when the export is
# profile-conditioned -- then prints a few documents' edits and the profile the first one was conditioned on. Any
# failure exits non-zero, so the array can wait on it. From the repository root:
#
#   REVISION=benchmaxx sbatch bash_scripts/detection_bench/smoke_radar_revision.sbatch
#   (bash_scripts/detection_bench/submit_radar_revision.sh submits both, the array with --dependency=afterok:<smoke id>)
#
# PROFILE_POOL=<dir> samples the profiles from that pool cache (`run_scrub --radar-profile-pool`); the check then also
# requires every sampled profile to state the export's `url` field, which the 21-field pool never does.
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=radar_rev_smoke
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --output=outputs/logs/detection_bench/scrub/radar_revision_smoke_%j.log

set -uo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
PYTHON_BIN=${PYTHON_BIN:-python}
# Where `python -m src.radar.hub.export` writes its exports.
EXPORTS="${EXPORTS:-outputs/hub}"
REVISION="${REVISION:?set REVISION to a PII-RADAR revision, e.g. benchmaxx}"
MODEL="${MODEL:-$EXPORTS/PII-RADAR-$REVISION}"
DOCUMENTS="${DOCUMENTS:-8}"
PROFILE_POOL="${PROFILE_POOL:-}"
POOL_ARGS=()
if [[ -n "$PROFILE_POOL" ]]; then
    POOL_ARGS=(--radar-profile-pool "$PROFILE_POOL")
fi
# QUANTIZATION=int8|nf4 quantizes the export's decoder on load, as the array tasks will (`--radar-quantization`).
QUANTIZATION="${QUANTIZATION:-}"
QUANT_ARGS=()
if [[ -n "$QUANTIZATION" ]]; then
    QUANT_ARGS=(--radar-quantization "$QUANTIZATION")
fi
BENCHMARKS=(nemotron_test pii_masking_300k_validation privasis_zero_hard privasis_zero_vanilla redact_full spy_legal
    spy_medical)
SMOKE_DIR="${SMOKE_DIR:-$REPOSITORY_ROOT/outputs/detection_bench/tmp/radar_revision_smoke_${REVISION}_${SLURM_JOB_ID:-local}}"
mkdir -p "$SMOKE_DIR"

# The export's remote code is copied under HF_MODULES_CACHE (default: inside HF_HOME); point it elsewhere when that
# disk is short of quota.
export HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="$SMOKE_DIR/hf_datasets"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "$(date +%F_%T) host=$(hostname) job=${SLURM_JOB_ID:-local} model=$MODEL pool=${PROFILE_POOL:-export} quant=${QUANTIZATION:-bf16} smoke_dir=$SMOKE_DIR"
nvidia-smi -L || exit 1

for bench in "${BENCHMARKS[@]}"; do
    head -n "$DOCUMENTS" "data/detection_bench/benchmarks/$bench/documents.jsonl"
done > "$SMOKE_DIR/documents.jsonl"
out="$SMOKE_DIR/documents.radar_$REVISION.jsonl"
started=$SECONDS
if ! "$PYTHON_BIN" -m src.detection_bench.commands.run_scrub --input "$SMOKE_DIR/documents.jsonl" --detector radar \
    --model "$MODEL" --output "$out" --device cuda:0 --batch-size 4 --keep-all --in-memory ${POOL_ARGS[@]+"${POOL_ARGS[@]}"} \
    ${QUANT_ARGS[@]+"${QUANT_ARGS[@]}"}; then
    echo "$(date +%F_%T) smoke FAILED: run_scrub exited non-zero after $(( SECONDS - started ))s"
    exit 1
fi
echo "$(date +%F_%T) scrubbed $(wc -l < "$out") rows in $(( SECONDS - started ))s"

"$PYTHON_BIN" - "$MODEL" "$out" "$(wc -l < "$SMOKE_DIR/documents.jsonl")" "$DOCUMENTS" "$PROFILE_POOL" <<'PY'
import json
import sys
from pathlib import Path

model_dir, output, expected, per_benchmark = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
profile_pool = sys.argv[5]
config = json.loads((model_dir / "config.json").read_text())
conditioned = config.get("profile_conditioned", True)
rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
problems = [] if len(rows) == expected else [f"{len(rows)} rows, expected {expected}"]
for column in ("scrubbed_text", "radar_copy_probabilities", "radar_replacements"):
    missing = sum(column not in row for row in rows)
    if missing:
        problems.append(f"{missing} rows without {column}")
with_profiles = sum("radar_profiles" in row for row in rows)
if with_profiles != (len(rows) if conditioned else 0):
    problems.append(f"{with_profiles} of {len(rows)} rows carry radar_profiles, conditioned={conditioned}")
if profile_pool and conditioned:
    profiles = [profile for row in rows for profile in json.loads(row.get("radar_profiles", "[]"))]
    without_url = sum("; url:" not in profile for profile in profiles)
    if without_url:
        problems.append(f"{without_url} of {len(profiles)} profiles from {profile_pool} state no url")
rewritten = sum(row.get("scrubbed_text") != row["text"] for row in rows)
edits = sum(len(json.loads(row.get("radar_replacements", "[]"))) for row in rows)
if not rewritten:
    problems.append("no row rewritten")
print(f"{model_dir.name}: revision={config.get('source_checkpoints', {}).get('revision')} "
      f"fields={len(config.get('profile_fields', []))} conditioned={conditioned} rows={len(rows)} "
      f"rewritten={rewritten} edits={edits}")
if conditioned and rows:
    print("first profile:", json.loads(rows[0].get("radar_profiles", "[]"))[:1])
# The first document of every benchmark block, with its gold labels and the edits the model made.
for row in rows[::per_benchmark]:
    gold = sorted({span["label"] for span in row.get("spans", [])})
    pairs = json.loads(row.get("radar_replacements", "[]"))
    print(f"--- gold labels {gold}; {len(pairs)} edits")
    for pair in pairs[:12]:
        print(f"    {pair.get('original')!r} -> {pair.get('replacement')!r}")
sys.exit("; ".join(problems) if problems else 0)
PY
status=$?
rm -rf "$HF_DATASETS_CACHE"
if (( status != 0 )); then
    echo "$(date +%F_%T) smoke FAILED for $MODEL"
    exit 1
fi
echo "$(date +%F_%T) smoke passed for $MODEL"
