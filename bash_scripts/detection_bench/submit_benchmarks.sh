#!/usr/bin/env bash
# Submit the seven scrub arrays over the external benchmarks from the repository root:
#
#   bash bash_scripts/detection_bench/submit_benchmarks.sh
#
# Each array writes data/detection_bench/scrubbed/<benchmark>/documents.<scrubber>.jsonl and logs to
# outputs/logs/detection_bench/scrub/, which this script creates because Slurm does not.
set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)
cd "$REPOSITORY_ROOT"
mkdir -p outputs/logs/detection_bench/scrub
for input in data/detection_bench/benchmarks/*/documents.jsonl; do
    [[ -f "$input" ]] || { echo "missing $input; run src.detection_bench.commands.build_benchmark first"; exit 1; }
done

submit() {
    # Prints the job id on stdout only; the human-readable line goes to stderr so `$(submit ...)` stays clean.
    local out
    out="$(sbatch "$1")"
    echo "$out ($1)" >&2
    echo "$out" | awk '{print $NF}'
}

cpu=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_cpu.sbatch)
gpu=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_gpu.sbatch)
piiranha=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_piiranha.sbatch)
pplx=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_pplx.sbatch)
anonymizer=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_anonymizer.sbatch)
openpipe_radar=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_openpipe_radar.sbatch)
radar=$(submit bash_scripts/detection_bench/run_scrub_benchmarks_radar.sbatch)

echo "arrays: cpu=$cpu gpu=$gpu piiranha=$piiranha pplx=$pplx anonymizer=$anonymizer openpipe_radar=$openpipe_radar radar=$radar"
echo "monitor: squeue -u $USER -r; grep -l 'finished ' outputs/logs/detection_bench/scrub/{$cpu,$gpu,$piiranha,$pplx,$anonymizer,$openpipe_radar,$radar}_*.log"
