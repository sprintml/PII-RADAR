#!/usr/bin/env bash
# Submit one PII-RADAR revision over the seven benchmarks as short single-item array tasks
# (bash_scripts/detection_bench/run_radar_revision_items.sbatch), behind a smoke test of the export
# (bash_scripts/detection_bench/smoke_radar_revision.sbatch). From the repository root, after
# `python -m src.radar.hub.export --revision <REVISION>`:
#
#   REVISION=pii_radar bash bash_scripts/detection_bench/submit_radar_revision.sh             # tag pii_radar
#   REVISION=benchmaxx bash bash_scripts/detection_bench/submit_radar_revision.sh             # tag radar_benchmaxx
#   REVISION=benchmaxx NO_SMOKE=1 bash bash_scripts/detection_bench/submit_radar_revision.sh  # resubmit missing items
#   REVISION=benchmaxx TAG=radar_benchmaxx_v2pool \
#       PROFILE_POOL=data/detection_bench/radar_profile_pools/10M_profiles_rendered_benchmaxx_qwen3_0.6B \
#       bash bash_scripts/detection_bench/submit_radar_revision.sh
#
# PROFILE_POOL samples the conditioning profiles from another pool cache (see run_radar_revision_items.sbatch); it is
# passed to the smoke test and every array task, so such a run needs its own TAG.
#
# The arrays are sized by run time so each task asks for a time limit the backfill scheduler can fit into a gap. The
# limits sit well above what one 0.6B process took in the radar_abl_* runs (Nemotron 54 min mean / 118 max, 300k and
# REDACT 22 / 40, SPY and Privasis 3-7 / 18), whose Nemotron and SPY medical tasks ran into 2 h / 30 min limits. Items
# already finished are left out, so a rerun resubmits only what is missing. The evaluation (span-eval warm, replaced
# spans, notebooks) is left to the caller: the tag has to be registered as a rewriter before its caches are warmed.
set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPOSITORY_ROOT=$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)
cd "$REPOSITORY_ROOT"
REVISION="${REVISION:?set REVISION to a PII-RADAR revision, e.g. benchmaxx}"
# The tag a revision is scored under is `radar_<REVISION>`, except the two builds whose tags the evaluation, the
# notebooks and the figures know by their own names: revision pii_radar is `pii_radar` (the paper's PII-RADAR row) and
# revision multiperson is `pii_radar_multipersonal`.
case "$REVISION" in
    pii_radar) DEFAULT_TAG=pii_radar ;;
    multiperson) DEFAULT_TAG=pii_radar_multipersonal ;;
    *) DEFAULT_TAG="radar_$REVISION" ;;
esac
TAG="${TAG:-$DEFAULT_TAG}"
PROFILE_POOL="${PROFILE_POOL:-}"
if [[ -n "$PROFILE_POOL" && "$TAG" == "$DEFAULT_TAG" ]]; then
    echo "PROFILE_POOL changes the conditioning: give the run its own TAG, not $TAG" >&2
    exit 1
fi
# QUANTIZATION=int8|nf4 quantizes the export's decoder on load (`run_scrub --radar-quantization`); the gate then
# differs from the bf16 run at a few tokens per 10k, so the run needs its own TAG (`radar_<REVISION>_<QUANTIZATION>`).
QUANTIZATION="${QUANTIZATION:-}"
if [[ -n "$QUANTIZATION" && "$TAG" == "$DEFAULT_TAG" ]]; then
    echo "QUANTIZATION changes the decoder: give the run its own TAG, e.g. ${DEFAULT_TAG}_$QUANTIZATION" >&2
    exit 1
fi
ITEM_DIR="outputs/logs/detection_bench/scrub/radar_revision_items"
mkdir -p "$ITEM_DIR"

declare -A BATCH_BY_BENCHMARK=(
    [nemotron_test]=16 [pii_masking_300k_validation]=16 [redact_full]=4
    [spy_medical]=8 [spy_legal]=8 [privasis_zero_hard]=2 [privasis_zero_vanilla]=2
)
# name|time|benchmarks
ARRAYS=(
    "nemotron|03:00:00|nemotron_test"
    "mid|01:30:00|pii_masking_300k_validation redact_full"
    "short|01:00:00|spy_medical spy_legal privasis_zero_hard privasis_zero_vanilla"
)

smoke=""
if [[ -z "${NO_SMOKE:-}" ]]; then
    smoke="$(REVISION="$REVISION" PROFILE_POOL="$PROFILE_POOL" QUANTIZATION="$QUANTIZATION" sbatch --parsable \
        --job-name="${TAG}_smoke" bash_scripts/detection_bench/smoke_radar_revision.sbatch)"
    echo "smoke: $smoke"
fi

ids=()
for spec in "${ARRAYS[@]}"; do
    IFS='|' read -r name time benchmarks <<< "$spec"
    items="$ITEM_DIR/$TAG.$name.txt"
    : > "$items"
    for bench in $benchmarks; do
        [[ -e "data/detection_bench/scrubbed/$bench/documents.$TAG.jsonl" ]] && continue
        echo "$bench ${BATCH_BY_BENCHMARK[$bench]}" >> "$items"
    done
    count="$(wc -l < "$items")"
    (( count == 0 )) && continue
    id="$(REVISION="$REVISION" TAG="$TAG" ITEMS="$items" PROFILE_POOL="$PROFILE_POOL" QUANTIZATION="$QUANTIZATION" \
        sbatch --parsable \
        --job-name="${TAG}_$name" \
        --array="0-$(( count - 1 ))" --time="$time" ${smoke:+--dependency=afterok:$smoke} \
        bash_scripts/detection_bench/run_radar_revision_items.sbatch)"
    echo "${TAG}_$name: $id ($count items, limit $time)"
    ids+=("$id")
done
if (( ${#ids[@]} == 0 )); then
    echo "nothing to submit: every item of $TAG is done"
    exit 0
fi
echo "scrub arrays: ${ids[*]} (logs outputs/logs/detection_bench/scrub/radar_revision_items/)"
