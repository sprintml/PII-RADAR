#!/usr/bin/env bash
# Make a method's results directory hold the unscrubbed control's results too,
# by relative symlinks to the method that trained it. The analysis compares
# every treatment with the control under the same <method>, but
# config/leakage/models/long_stories_short_random.yaml has no scenario0 entry: its
# control is long_stories_short's.
#
#   bash bash_scripts/leakage/attacks/link_control.bash <informia|extraction> <control method> <method> [control prefix]
#
#   bash bash_scripts/leakage/attacks/link_control.bash informia long_stories_short long_stories_short_random
#   bash bash_scripts/leakage/attacks/link_control.bash extraction long_stories_short long_stories_short_random
#
# Links every <root>/<control method>/<control prefix>* directory (default prefix
# olmo_long_stories_scenario0_ref_) as <root>/<method>/<same name>; existing entries
# are left alone. CPU only, instant: run it directly.

set -euo pipefail

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
ATTACKS_DIR=$(dirname "$SCRIPT_PATH")
REPOSITORY_ROOT=$(cd "$ATTACKS_DIR/../../.." && pwd)
cd "$REPOSITORY_ROOT"
# shellcheck source=common.bash
source "$ATTACKS_DIR/common.bash"

KIND=${1:?usage: $0 <informia|extraction> <control method> <method> [control prefix]}
CONTROL_METHOD=${2:?missing control method}
METHOD=${3:?missing method}
PREFIX=${4:-olmo_long_stories_scenario0_ref_}
case "$KIND" in
    informia) ROOT=$LEAKAGE_INFORMIA_ROOT ;;
    extraction) ROOT=$LEAKAGE_EXTRACTION_ROOT ;;
    *) echo "first argument must be informia or extraction, got $KIND" >&2; exit 2 ;;
esac

mkdir -p "$ROOT/$METHOD"
linked=0
for source_dir in "$ROOT/$CONTROL_METHOD/$PREFIX"*; do
    [[ -d $source_dir ]] || continue
    name=$(basename "$source_dir")
    target="$ROOT/$METHOD/$name"
    if [[ -e $target || -L $target ]]; then
        echo "[keep] $target"
        continue
    fi
    ln -s "../$CONTROL_METHOD/$name" "$target"
    echo "[link] $target -> ../$CONTROL_METHOD/$name"
    linked=$((linked + 1))
done
[[ $linked -gt 0 ]] || echo "nothing linked: no new $ROOT/$CONTROL_METHOD/${PREFIX}* directories"
