"""Per-PII-type detection rates of every treatment, counted from the reference pickles (Fig. 2's x axis).

A treatment's pickles keep a row for every PII its scrubber left verbatim in the
document, and the unscrubbed baseline's pickles a row for every PII, over the same
users. So per PII type::

    detection rate = 1 - |treatment keys| / |baseline keys|

with the documents of ``pii_floor_injected.json`` (the originals planted back into
each half so that every type keeps a floor of missed PII) left out of both counts.
The floor manifest is read from ``<splits-root>/<treatment>/pii_floor_injected.json``,
where ``<treatment>`` is the strategy without its corpus prefix
(``long_stories_openpipe`` -> ``openpipe``); a treatment without one has no floor.

The output is the layout of ``config/visualization/mia_detection.yaml`` (version 1,
``rates: {corpus: {pii_type: {scrubber: rate}}}``). The paper's Long Stories (Short) rates in
that file are the scrub evaluation's measurements; this count reproduces them to
within a fraction of a point, and is the reading for a run that has no measurement.

    python -m src.edit_regen.leakage.analysis.detection_rates --method long_stories_short
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from ..paths import RESULTS_ROOT, SPLITS_ROOT
from .evaluate_mia import (
    DATASET_CONFIG_DIR,
    DEFAULT_BASELINE_STRATEGY,
    PII_TYPES,
    REFERENCE_GROUP,
    _pickle_paths,
    index_strategy_dirs,
    load_configured_strategies,
    load_strategy_keys,
    resolve_model_dirs,
)

FLOOR_MANIFEST = "pii_floor_injected.json"
FLOOR_HALVES = ("members", "non_members")


def floor_users(splits_root: Path, treatment: str) -> set[str]:
    """The users whose original document was planted back into the treatment's split; empty without a manifest."""
    path = splits_root / treatment / FLOOR_MANIFEST
    if not path.is_file():
        return set()
    manifest = json.loads(path.read_text())
    return {str(user) for half in FLOOR_HALVES for user in manifest.get(half, [])}


def split_strategy(strategy: str, corpus: str) -> str:
    if not strategy.startswith(f"{corpus}_"):
        raise ValueError(f"{strategy} does not start with the corpus prefix {corpus}_")
    return strategy[len(corpus) + 1 :]


def type_counts(keys, excluded: set[str]) -> Counter:
    return Counter(pii_type for user_id, pii_type in keys if user_id not in excluded)


def detection_rates(
    reference_root: Path,
    config_dir: Path,
    splits_root: Path,
    *,
    baseline_strategy: str = DEFAULT_BASELINE_STRATEGY,
    corpus: str | None = None,
) -> tuple[str, dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    """``(corpus, {pii_type: {scrubber: rate}}, {scrubber: {pii_type: missed count}})`` of one run."""
    strategy_dirs = index_strategy_dirs(resolve_model_dirs(reference_root, None), set(load_configured_strategies(config_dir)))
    if baseline_strategy not in strategy_dirs:
        raise FileNotFoundError(f"No {baseline_strategy} pickles under {reference_root}")
    corpus = corpus or baseline_strategy.rsplit("_", 1)[0]
    baseline_keys = load_strategy_keys(*_pickle_paths(strategy_dirs[baseline_strategy], baseline_strategy))

    rates: dict[str, dict[str, float]] = {pii_type: {} for pii_type in PII_TYPES}
    missed: dict[str, dict[str, int]] = {}
    for strategy, model_dir in sorted(strategy_dirs.items()):
        if strategy == baseline_strategy:
            continue
        treatment = split_strategy(strategy, corpus)
        excluded = floor_users(splits_root, treatment)
        keys = load_strategy_keys(*_pickle_paths(model_dir, strategy))
        if stray := keys - baseline_keys:
            raise ValueError(f"{strategy} keeps {len(stray)} PII the baseline does not have; different splits?")
        kept, total = type_counts(keys, excluded), type_counts(baseline_keys, excluded)
        missed[treatment] = {pii_type: kept[pii_type] for pii_type in PII_TYPES}
        for pii_type in PII_TYPES:
            if total[pii_type]:
                rates[pii_type][treatment] = round(1 - kept[pii_type] / total[pii_type], 4)
    return corpus, rates, missed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--base-dir", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--config-dir", type=Path, default=DATASET_CONFIG_DIR)
    parser.add_argument("--splits-root", type=Path, default=SPLITS_ROOT)
    parser.add_argument("--baseline-strategy", default=DEFAULT_BASELINE_STRATEGY)
    parser.add_argument("--corpus", default=None, help="Corpus key of the rates (default: the baseline's prefix).")
    parser.add_argument("--output", type=Path, default=None, help="Default: <base-dir>/<method>/detection_rates.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_root = args.base_dir / args.method / REFERENCE_GROUP
    corpus, rates, missed = detection_rates(
        reference_root,
        args.config_dir,
        args.splits_root,
        baseline_strategy=args.baseline_strategy,
        corpus=args.corpus,
    )
    document = {
        "version": 1,
        "sources": {corpus: f"1 - share of {args.baseline_strategy}'s PII kept in each treatment's pickles under "
                            f"{reference_root}, floor-injected documents left out"},
        "rates": {corpus: rates},
        "missed_counts": missed,
    }  # fmt: skip
    output = args.output or args.base_dir / args.method / "detection_rates.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(document, sort_keys=False, width=120))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
