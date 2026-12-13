#!/usr/bin/env bash
# A Blablador-served scrubber (src/detection_bench/pii_detect/blablador.py) over the seven external benchmarks:
# `qwen38_27b` (the shared prompted-LLM masker on Qwen3.8-27B) or `shinrai_pii` (innovius' ShinrAI PII 1.3 anonymizer).
#
# CPU only: the work is HTTP requests, paced below BLABLADOR_RPM (Blablador limits requests per minute per model and
# account) with BLABLADOR_CONCURRENCY in flight. Array tasks are (benchmark, shard) pairs -- the six smaller
# benchmarks are tasks 0-5, Nemotron's ten 10k-document shards tasks 6-15. One key runs its tasks with `%1` (they
# share its budget); further keys (BLABLADOR_KEY_VAR) take disjoint task lists in parallel. Answers are cached in
# data/detection_bench/llm_cache/<tag>[.<key>].jsonl, so a killed or resubmitted task resumes without asking again,
# under any key.
#
# Outputs land in data/detection_bench/scrubbed/<benchmark>/staging/[shards/] -- outside the `documents.*.jsonl` glob
# the evals discover -- until all seven are complete (`PROMOTE=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch`
# merges and promotes). A run that ended with rows the API refused for good keeps its output aside as
# `<output>.api_errors` and fails, so a resubmission retries just those. Submit from the repository root:
#
#     sbatch --array=0-4,12-14%1 --export=ALL,DETECTOR=qwen38_27b \
#         bash_scripts/detection_bench/run_scrub_benchmarks_blablador.sbatch
#     sbatch --array=6-11%1 --export=ALL,DETECTOR=qwen38_27b,BLABLADOR_KEY_VAR=BLABLADOR_API_KEY_ANT \
#         bash_scripts/detection_bench/run_scrub_benchmarks_blablador.sbatch
# OUT_ROOT=<dir> writes `<dir>/<benchmark>/[shards/]` directly instead (no staging): the prompt ablation
# (`qwen38_27b_generic`) keeps its outputs outside data/detection_bench/scrubbed, so the evals never list it as a
# system. Smoke test, the first rows of each benchmark unsharded (array index = benchmark), in
# data/detection_bench/scrubbed/_blablador_smoke/:
#     sbatch --array=0-6%1 --export=ALL,DETECTOR=qwen38_27b,SCRUB_LIMIT=50 \
#         bash_scripts/detection_bench/run_scrub_benchmarks_blablador.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=blablador
#SBATCH --gres=gpu:0
#SBATCH --mem=16G
#SBATCH -c 2
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --array=0-15%1
#SBATCH --output=outputs/logs/detection_bench/scrub/%A_%a_blablador.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub

DETECTOR="${DETECTOR:?set DETECTOR=qwen38_27b or DETECTOR=shinrai_pii}"
# Limits are per account, so a second key (BLABLADOR_KEY_VAR=BLABLADOR_API_KEY_ANT) runs other tasks in parallel;
# its job appends to its own answer cache (`<tag>.ant.jsonl`) while reading every cache file of the tag.
KEY_VAR="${BLABLADOR_KEY_VAR:-BLABLADOR_API_KEY}"
if [[ -z "${!KEY_VAR:-}" ]]; then
    echo "ERROR: $KEY_VAR is not set (submit with --export=ALL from a shell that has it)"
    exit 1
fi
export BLABLADOR_API_KEY="${!KEY_VAR}"
if [[ "$KEY_VAR" != BLABLADOR_API_KEY ]]; then
    suffix="${KEY_VAR#BLABLADOR_API_KEY_}"
    export BLABLADOR_CACHE_SUFFIX="${BLABLADOR_CACHE_SUFFIX:-${suffix,,}}"
fi

TMP_ROOT="${TMPDIR:-/tmp}"
if [[ "$(df --output=avail -m "$TMP_ROOT" 2>/dev/null | tail -1 | tr -d ' ')" -lt 20480 ]]; then
    TMP_ROOT="$REPOSITORY_ROOT/outputs/detection_bench/tmp"
fi
export HF_DATASETS_CACHE="$TMP_ROOT/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

PYTHON_BIN=${PYTHON_BIN:-python}

# Measured 2026-10-06 (per key and model, 60 s windows): `alias-anonymizer` (ShinrAI) and `alias-qwen3.8-27b` allow
# 10 requests, `alias-code` (Qwen3.8-27B-FP8) 40. Every request past the budget doubles the lockout (Retry-After
# 60, 120, 240, ... 3600 s), so the pace stays below the budget instead of probing it.
case "$DETECTOR" in
    qwen38_27b | qwen38_27b_generic) default_rpm=36; default_concurrency=16 ;;
    shinrai_pii) default_rpm=9; default_concurrency=3 ;;
    *) default_rpm=9; default_concurrency=4 ;;
esac
export BLABLADOR_RPM="${BLABLADOR_RPM:-$default_rpm}"
export BLABLADOR_CONCURRENCY="${BLABLADOR_CONCURRENCY:-$default_concurrency}"

INPUTS=(
    data/detection_bench/benchmarks/privasis_zero_vanilla/documents.jsonl
    data/detection_bench/benchmarks/privasis_zero_hard/documents.jsonl
    data/detection_bench/benchmarks/spy_legal/documents.jsonl
    data/detection_bench/benchmarks/spy_medical/documents.jsonl
    data/detection_bench/benchmarks/redact_full/documents.jsonl
    data/detection_bench/benchmarks/pii_masking_300k_validation/documents.jsonl
    data/detection_bench/benchmarks/nemotron_test/documents.jsonl
)

SHARDS=(1 1 1 1 1 1 10)

task_input=()
task_shard=()
task_total=()
for i in "${!INPUTS[@]}"; do
    for ((s = 0; s < SHARDS[i]; s++)); do
        task_input+=("${INPUTS[$i]}")
        task_shard+=("$s")
        task_total+=("${SHARDS[$i]}")
    done
done

task=${SLURM_ARRAY_TASK_ID:-0}
if [[ -n "${SCRUB_LIMIT:-}" ]]; then
    task_input=("${INPUTS[$task]:-}")
    task_shard=(0)
    task_total=(1)
    task=0
fi
if (( task >= ${#task_input[@]} )) || [[ -z "${task_input[$task]}" ]]; then
    echo "no task ${SLURM_ARRAY_TASK_ID:-0}"
    exit 0
fi
input="${task_input[$task]}"
shard_index="${task_shard[$task]}"
num_shards="${task_total[$task]}"
stem="${input##*/}"
stem="${stem%.*}"
parent="$(basename "$(dirname "$input")")"

limit_args=()
if [[ -n "${SCRUB_LIMIT:-}" ]]; then
    limit_args=(--limit "$SCRUB_LIMIT")
    out_dir="${OUT_ROOT:-data/detection_bench/scrubbed}/_blablador_smoke/${parent}"
elif [[ -n "${OUT_ROOT:-}" ]]; then
    out_dir="${OUT_ROOT}/${parent}"
else
    out_dir="data/detection_bench/scrubbed/${parent}/staging"
fi
if (( num_shards > 1 )); then
    output="${out_dir}/shards/${stem}.${DETECTOR}.${shard_index}-of-${num_shards}.jsonl"
else
    output="${out_dir}/${stem}.${DETECTOR}.jsonl"
fi
promoted="${OUT_ROOT:-data/detection_bench/scrubbed}/${parent}/${stem}.${DETECTOR}.jsonl"
mkdir -p "$(dirname "$output")"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-0} detector=$DETECTOR input=$input shard=$shard_index/$num_shards output=$output"
echo "key=$KEY_VAR cache_suffix=${BLABLADOR_CACHE_SUFFIX:-none} rpm=$BLABLADOR_RPM concurrency=$BLABLADOR_CONCURRENCY limit=${SCRUB_LIMIT:-none}"

if [[ -f "$output" || ( -z "${SCRUB_LIMIT:-}" && -f "$promoted" ) ]]; then
    echo "skip: output already exists"
    exit 0
fi

metrics_key="${output#data/detection_bench/scrubbed/}"
metrics_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
metrics_csv="${SCRUB_METRICS_DIR:-outputs/detection_bench/scrub_metrics}/${metrics_key//\//_}__${metrics_id}.csv"
mkdir -p "$(dirname "$metrics_csv")"
# The previous task of this array may have spent the current minute's budget.
sleep "${BLABLADOR_START_DELAY:-65}"
"$PYTHON_BIN" -m src.detection_bench.commands.run_scrub \
    --input "$input" \
    --detector "$DETECTOR" \
    --output "$output" \
    --batch-size "${BLABLADOR_BATCH_SIZE:-512}" \
    --num-shards "$num_shards" \
    --shard-index "$shard_index" \
    "${limit_args[@]}" \
    --keep-all \
    --metrics-csv "$metrics_csv"

api_errors=$(grep -c '"llm_status":"api_error"' "$output" || true)
echo "status counts:"
grep -o '"llm_status":"[a-z_]*"' "$output" | sort | uniq -c
if (( api_errors > 0 )); then
    mv "$output" "${output}.api_errors"
    echo "ERROR: $api_errors rows failed at the API; moved the output aside, resubmit to retry them"
    exit 1
fi
echo "finished $output"
