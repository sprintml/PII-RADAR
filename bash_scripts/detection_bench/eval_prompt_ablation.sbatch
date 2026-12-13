#!/usr/bin/env bash
# Finish and score the generic-prompt ablation, CPU only. For every model in MODELS, merge `<model>_generic`'s shards
# where they were written (SOURCE_ROOT, default ROOT), symlink the merged file into ROOT when it lives elsewhere,
# check every benchmark's output is complete, then score each model's two prompts
# (src/detection_bench/commands/eval_prompt_ablation.py, tables in outputs/detection_bench/ablations/prompt_generic/).
# Chain it behind the scrub arrays, from the repository root:
#     sbatch --dependency=afterok:<array job> bash_scripts/detection_bench/eval_prompt_ablation.sbatch
#     sbatch --dependency=afterok:<a>:<b>:<c> --export=ALL,MODELS="gemma4_e4b qwen38_27b",\
#         SOURCE_ROOT=<directory the ablation outputs were written to> bash_scripts/detection_bench/eval_prompt_ablation.sbatch
# PYTHON_BIN overrides the interpreter.
#SBATCH --job-name=prompt_ablation
#SBATCH --gres=gpu:0
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/detection_bench/scrub/%j_prompt_ablation.log

set -euo pipefail

# sbatch runs a spooled copy of this file; there the repository root is the submit directory.
SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPOSITORY_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[[ -d "$REPOSITORY_ROOT/src/detection_bench" ]] || REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
PYTHON_BIN=${PYTHON_BIN:-python}
ROOT=data/detection_bench/ablations/prompt_generic
SOURCE_ROOT="${SOURCE_ROOT:-$ROOT}"
MODELS="${MODELS:-gemma4_e4b}"
BENCHMARKS=(nemotron_test redact_full pii_masking_300k_validation spy_legal spy_medical privasis_zero_hard privasis_zero_vanilla)

echo "host=$(hostname) job=$SLURM_JOB_ID root=$ROOT source_root=$SOURCE_ROOT models=$MODELS"
model_args=()
for model in $MODELS; do
    tag="${model}_generic"
    model_args+=(--model "$model")
    for bench in "${BENCHMARKS[@]}"; do
        target="$ROOT/$bench/documents.$tag.jsonl"
        if [[ ! -e "$target" ]]; then
            source="$SOURCE_ROOT/$bench/documents.$tag.jsonl"
            if [[ ! -f "$source" && -d "$SOURCE_ROOT/$bench/shards" ]]; then
                "$PYTHON_BIN" -m src.detection_bench.commands.merge_scrub_shards \
                    --shards-dir "$SOURCE_ROOT/$bench/shards" --split documents --scrubber "$tag"
            fi
            if [[ -f "$source" && "$source" != "$target" ]]; then
                mkdir -p "$ROOT/$bench"
                ln -s "$(realpath "$source")" "$target"
            fi
        fi
        expected=$(wc -l < "data/detection_bench/benchmarks/$bench/documents.jsonl")
        found=$(wc -l < "$target" 2>/dev/null || echo 0)
        if (( found != expected )); then
            echo "ERROR: $target has $found of $expected lines"
            exit 1
        fi
        echo "$target: $found / $expected lines"
    done
done
"$PYTHON_BIN" -m src.detection_bench.commands.eval_prompt_ablation "${model_args[@]}" --workers "${WORKERS:-14}"
echo "finished prompt ablation"
