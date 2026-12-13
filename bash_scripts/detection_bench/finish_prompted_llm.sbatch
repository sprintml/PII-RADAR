#!/usr/bin/env bash
# Finish a prompted-LLM / Blablador run over the seven external benchmarks, CPU only:
#   MERGE=1    join `<bench>/shards/documents.<TAG>.<i>-of-<n>.jsonl` (sharded GPU runs) into `<bench>/documents.<TAG>.jsonl`
#   PROMOTE=1  merge `<bench>/staging/shards/` parts, then move `<bench>/staging/documents.<TAG>.jsonl` up once ALL
#              seven are complete (API runs), so the evals never see a partial system
#   TWIN=1     derive `<bench>/documents.<TAG>_replace.jsonl` (src/detection_bench/commands/derive_llm_surrogates.py)
#              from the masker output
# `<bench>` is data/detection_bench/scrubbed/<benchmark>. Every step checks the line count against the benchmark's
# documents.jsonl and skips work already done. Submit from the repository root:
#
#     sbatch --export=ALL,TAG=gemma4_e4b,MERGE=1,TWIN=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch
#     sbatch --export=ALL,TAG=qwen38_27b,PROMOTE=1,TWIN=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch
#     sbatch --export=ALL,TAG=shinrai_pii,PROMOTE=1 bash_scripts/detection_bench/finish_prompted_llm.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=finish_llm
#SBATCH --gres=gpu:0
#SBATCH --mem=32G
#SBATCH -c 4
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_finish_llm.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
export PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-python}
TAG="${TAG:?set TAG}"
BENCHMARKS=(nemotron_test redact_full pii_masking_300k_validation spy_legal spy_medical privasis_zero_hard privasis_zero_vanilla)

lines() { wc -l < "$1" | tr -d ' '; }

if [[ "${MERGE:-0}" == 1 ]]; then
    for bench in "${BENCHMARKS[@]}"; do
        target="data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl"
        if [[ -f "$target" ]]; then
            continue
        fi
        if compgen -G "data/detection_bench/scrubbed/$bench/shards/documents.$TAG.*-of-*.jsonl" > /dev/null; then
            "$PYTHON_BIN" -m src.detection_bench.commands.merge_scrub_shards \
                --shards-dir "data/detection_bench/scrubbed/$bench/shards" --split documents --scrubber "$TAG"
        fi
    done
fi

if [[ "${PROMOTE:-0}" == 1 ]]; then
    for bench in "${BENCHMARKS[@]}"; do
        staging="data/detection_bench/scrubbed/$bench/staging"
        if [[ ! -f "$staging/documents.$TAG.jsonl" && ! -f "data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl" ]] \
            && compgen -G "$staging/shards/documents.$TAG.*-of-*.jsonl" > /dev/null; then
            "$PYTHON_BIN" -m src.detection_bench.commands.merge_scrub_shards \
                --shards-dir "$staging/shards" --split documents --scrubber "$TAG"
        fi
    done
    for bench in "${BENCHMARKS[@]}"; do
        staged="data/detection_bench/scrubbed/$bench/staging/documents.$TAG.jsonl"
        target="data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl"
        if [[ -f "$target" ]]; then
            continue
        fi
        if [[ ! -f "$staged" ]] || (( $(lines "$staged") != $(lines "data/detection_bench/benchmarks/$bench/documents.jsonl") )); then
            echo "not promoting $TAG: $staged is missing or incomplete"
            exit 1
        fi
    done
    for bench in "${BENCHMARKS[@]}"; do
        staged="data/detection_bench/scrubbed/$bench/staging/documents.$TAG.jsonl"
        if [[ -f "$staged" ]]; then
            mv "$staged" "data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl"
            echo "promoted $staged"
        fi
    done
fi

for bench in "${BENCHMARKS[@]}"; do
    target="data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl"
    expected=$(lines "data/detection_bench/benchmarks/$bench/documents.jsonl")
    if [[ ! -f "$target" ]]; then
        echo "missing $target"
        continue
    fi
    echo "$target: $(lines "$target") / $expected lines"
    if [[ "${TWIN:-0}" == 1 ]]; then
        if (( $(lines "$target") != expected )); then
            echo "ERROR: $target is incomplete; no twin"
            exit 1
        fi
        "$PYTHON_BIN" -m src.detection_bench.commands.derive_llm_surrogates --input "$target"
    fi
done
echo "finished $TAG"
