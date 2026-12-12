"""Bootstrapped PII-level MIA scores of every treatment, and of the unscrubbed models on every treatment's missed PII.

Reads the pickles of ``prepare_reference_losses`` under
``<base-dir>/<method>/reference_pii_losses/<model>/<strategy>_{members,non_members}.pkl``
and writes two CSVs beside them:

1. ``privasis_<score>_<N>refs_raw.csv``: each treatment's models attacked on that
   treatment's own PII rows, i.e. the PII its scrubber missed (``model == dataset``).
2. ``privasis_<score>_<N>refs_<baseline>_fn_raw.csv``: the transfer analysis. The
   models are always the unscrubbed baseline (``long_stories_scenario0``) and each
   dataset is another treatment's missed-PII key set. Every scrubber ran on the
   same source data and split, so the baseline models trained on all of those PII,
   and each treatment's leftover PII is attacked under a fully unscrubbed training set.

The MIA leakage gain is (1) over (2) for the same strategy, PII type, target and
draw; ``src.edit_regen.visualization.mia`` computes it from these two files.

Every target model ``i`` in ``0..N-1`` is attacked on its own: TPR@FPR and AUC are
computed within each PII type over 500 draws that keep 95% of the members and all
non-members. Rows: ``model, dataset, pii_type, ref_idx, score, AUC, TPR@1%FPR,
TPR@5%FPR, bootstrap_idx`` (percentages; ``score`` is ``--metric``).

Both CSVs are updated incrementally: a ``(model, dataset)`` pair already present is
kept and only new ones are appended. ``--force`` recomputes everything.

    python -m src.edit_regen.leakage.analysis.evaluate_mia --method long_stories_short --score informia --parallel 8
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ..paths import CONFIG_ROOT, RESULTS_ROOT
from .metrics import METRICS, score_attack

PII_TYPES = ["credit_card|number", "email", "name", "phone_number", "public_ipv4"]
PII_KEY_COLUMNS = ("user_id", "pii_type")
MEMBER_SUFFIX = "_members"
NON_MEMBER_SUFFIX = "_non_members"
REFERENCE_GROUP = "reference_pii_losses"
DATASET_CONFIG_DIR = CONFIG_ROOT / "datasets"
# The source pipeline's output prefix; the visualization's recipes name the CSVs by it.
OUTPUT_PREFIX = "privasis"
LEGACY_STRATEGY_PREFIX = "privasis_"
DEFAULT_BASELINE_STRATEGY = "long_stories_scenario0"
# TPR@5%FPR only resolves a real ROC point once 5% of the negatives is at least
# one row; below that np.interp extrapolates from the (0, tpr) corner instead.
DEFAULT_MIN_CLASS_COUNT = 20
NUM_BOOTSTRAPS = 500
SAMPLE_FRACTION = 0.95
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class Scenario:
    model: str
    dataset: str
    members_path: Path
    non_members_path: Path
    key_filter: frozenset[tuple[str, str]] | None = None
    """Optional ``(user_id, pii_type)`` keys the loaded rows are restricted to."""

    @property
    def label(self) -> str:
        return self.model if self.model == self.dataset else f"{self.model} on {self.dataset}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="Run directory under --base-dir, e.g. long_stories_short.")
    parser.add_argument("--models", nargs="+", default=None, help="Model directories to evaluate (default: all).")
    parser.add_argument("--strategies", nargs="+", default=None, help="Strategies to evaluate (default: all).")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DATASET_CONFIG_DIR,
        help="Dataset registry whose <strategy>_members / <strategy>_non_members pairs name the strategies.",
    )
    parser.add_argument("--baseline-strategy", default=DEFAULT_BASELINE_STRATEGY)
    parser.add_argument("--baseline-model", default=None, help="Model directory of the baseline pickles.")
    parser.add_argument("--fn-strategies", nargs="+", default=None, help="Strategies attacked on the baseline.")
    parser.add_argument("--skip-fn-analysis", action="store_true")
    parser.add_argument("--num-refs", type=int, default=4, help="Even number of models to use (default: 4).")
    parser.add_argument(
        "--min-class-count",
        type=int,
        default=DEFAULT_MIN_CLASS_COUNT,
        help="Skip a PII type / target cell when either class has fewer rows (0 scores every cell).",
    )
    parser.add_argument("--metric", choices=METRICS, default="TPR@5%FPR", help="Metric stored in `score`.")
    parser.add_argument(
        "--score",
        choices=("rmia", "informia"),
        default="informia",
        help="'informia' on InfoRMIA pickles (the paper), or 'rmia' on per-token loss pickles.",
    )
    parser.add_argument("--base-dir", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=None, help="Explicit per-scenario CSV path.")
    parser.add_argument("--output-fn", type=Path, default=None, help="Explicit transfer CSV path.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--parallel", type=int, default=min(4, os.cpu_count() or 1))
    return parser.parse_args()


def validate_num_refs(num_refs: int) -> None:
    if num_refs < 4 or num_refs % 2:
        raise ValueError(f"--num-refs must be an even integer of at least 4; got {num_refs}.")


def reference_indices(ref_idx: int, num_refs: int) -> list[int]:
    """Every reference outside ``ref_idx``'s adjacent pair."""
    validate_num_refs(num_refs)
    if not 0 <= ref_idx < num_refs:
        raise IndexError(f"Reference index {ref_idx} is outside [0, {num_refs}).")
    pair_start = (ref_idx // 2) * 2
    return [i for i in range(num_refs) if i not in (pair_start, pair_start + 1)]


def load_configured_strategies(config_dir: Path) -> list[str]:
    """Strategies the registry declares as both ``<strategy>_members`` and ``<strategy>_non_members``."""
    order: list[str] = []
    members: set[str] = set()
    non_members: set[str] = set()
    config_paths = sorted(config_dir.glob("*.yaml"))
    if not config_paths:
        raise FileNotFoundError(f"No dataset configs in {config_dir}.")
    for config_path in config_paths:
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        for name in data if isinstance(data, dict) else ():
            if not isinstance(name, str):
                continue
            if name.endswith(NON_MEMBER_SUFFIX):
                base, side = name[: -len(NON_MEMBER_SUFFIX)], non_members
            elif name.endswith(MEMBER_SUFFIX):
                base, side = name[: -len(MEMBER_SUFFIX)], members
            else:
                continue
            side.add(base)
            if base not in order:
                order.append(base)
    paired = [strategy for strategy in order if strategy in members and strategy in non_members]
    if not paired:
        raise ValueError(f"No member/non-member strategy pairs in {config_dir}.")
    return paired


def _pickle_paths(model_dir: Path, strategy: str) -> tuple[Path, Path]:
    return model_dir / f"{strategy}{MEMBER_SUFFIX}.pkl", model_dir / f"{strategy}{NON_MEMBER_SUFFIX}.pkl"


def build_scenarios(model_dir: Path, strategies: Sequence[str]) -> list[Scenario]:
    """One self-attack per strategy from its member/non-member pickle pair."""
    scenarios = []
    for strategy in strategies:
        members_path, non_members_path = _pickle_paths(model_dir, strategy)
        if not members_path.is_file() or not non_members_path.is_file():
            raise FileNotFoundError(f"Missing {members_path.name} or {non_members_path.name} in {model_dir}.")
        scenarios.append(Scenario(strategy, strategy, members_path, non_members_path))
    return scenarios


def load_frame(path: Path) -> pd.DataFrame:
    with path.open("rb") as handle:
        frame = pickle.load(handle)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame in {path}; got {type(frame)}.")
    return frame.reset_index()


def load_scenario(scenario: Scenario) -> pd.DataFrame:
    data = pd.concat([load_frame(scenario.members_path), load_frame(scenario.non_members_path)], ignore_index=True)
    if scenario.key_filter is None:
        return data
    if missing := set(PII_KEY_COLUMNS).difference(data.columns):
        raise ValueError(f"{scenario.label} lacks {sorted(missing)} to restrict rows to missed PII.")
    keys = pd.MultiIndex.from_arrays([data[column] for column in PII_KEY_COLUMNS])
    filtered = data.loc[keys.isin(list(scenario.key_filter))].reset_index(drop=True)
    if filtered.empty:
        raise ValueError(f"No {scenario.model} rows match the {len(scenario.key_filter)} missed PII of {scenario.dataset}.")
    return filtered


def load_strategy_keys(members_path: Path, non_members_path: Path) -> frozenset[tuple[str, str]]:
    """The ``(user_id, pii_type)`` keys of a strategy's pickles: exactly the PII its scrubber missed."""
    keys: set[tuple[str, str]] = set()
    for path in (members_path, non_members_path):
        frame = load_frame(path)
        if missing := set(PII_KEY_COLUMNS).difference(frame.columns):
            raise ValueError(f"{path} lacks {sorted(missing)} to identify missed PII.")
        keys.update(zip(*(frame[column] for column in PII_KEY_COLUMNS)))
    return frozenset(keys)


def prepare_arrays(data: pd.DataFrame, num_refs: int, scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Per row and reference: the token-summed signal and whether that reference trained on the row."""
    if missing := {"pii_losses", "in_out", "pii_type"}.difference(data.columns):
        raise ValueError(f"{scenario.label} is missing columns: {sorted(missing)}.")
    sums, labels = [], []
    for row_idx, (losses, in_out) in enumerate(zip(data["pii_losses"], data["in_out"])):
        losses, in_out = np.asarray(losses), np.asarray(in_out)
        available = min(losses.shape[0] if losses.ndim else 0, in_out.shape[0] if in_out.ndim else 0)
        if losses.ndim < 2 or in_out.ndim != 1 or available < num_refs:
            raise ValueError(
                f"{scenario.label} row {row_idx} has {available} usable reference models, fewer than "
                f"--num-refs={num_refs} (pii_losses shape={losses.shape}, in_out shape={in_out.shape})."
            )
        sums.append(losses[:num_refs].sum(axis=1))
        labels.append(in_out[:num_refs] == -1)
    return np.stack(sums), np.stack(labels)


def target_scores(loss_sums: np.ndarray, ref_idx: int, num_refs: int, score: str) -> np.ndarray:
    """Higher-is-member scores against target model ``ref_idx``.

    ``informia``: the pickles hold negated per-token InfoRMIA scores, which already
    compare the target against its IN and OUT references, so the score is the
    negated token sum. ``rmia``: p(x|target) over the mean p(x|reference) of the
    references outside the target's pair.
    """
    if score == "informia":
        return -loss_sums[:, ref_idx]
    probabilities = np.exp(-loss_sums)
    return probabilities[:, ref_idx] / probabilities[:, reference_indices(ref_idx, num_refs)].mean(axis=1)


def evaluate_scenario(
    scenario: Scenario,
    num_refs: int,
    metric: str,
    min_class_count: int = DEFAULT_MIN_CLASS_COUNT,
    score: str = "informia",
    num_bootstraps: int = NUM_BOOTSTRAPS,
    sample_fraction: float = SAMPLE_FRACTION,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, object]]:
    """Bootstrap rows of one scenario: per target and PII type, ``num_bootstraps`` member subsamples."""
    data = load_scenario(scenario)
    loss_sums, labels = prepare_arrays(data, num_refs, scenario)
    pii_values = data["pii_type"].to_numpy()
    results: list[dict[str, object]] = []

    for ref_idx in range(num_refs):
        ratios = target_scores(loss_sums, ref_idx, num_refs, score)
        for pii_type in PII_TYPES:
            mask = pii_values == pii_type
            scores = ratios[mask]
            type_labels = labels[mask, ref_idx]
            if not len(scores):
                print(f"No rows for PII type '{pii_type}' in {scenario.label}.")
                continue
            if np.unique(type_labels).size < 2:
                print(
                    f"Skipping PII type '{pii_type}', ref {ref_idx}, scenario {scenario.label}: "
                    f"only one membership class present ({len(type_labels)} row(s))."
                )
                continue
            member_scores, non_member_scores = scores[type_labels], scores[~type_labels]
            member_labels, non_member_labels = type_labels[type_labels], type_labels[~type_labels]
            member_count, non_member_count = len(member_scores), len(non_member_scores)
            if min(member_count, non_member_count) < min_class_count:
                print(
                    f"Skipping PII type '{pii_type}', ref {ref_idx}, scenario {scenario.label}: "
                    f"{member_count} member(s) and {non_member_count} non-member(s) are below "
                    f"--min-class-count={min_class_count}."
                )
                continue

            rng = np.random.RandomState(seed)
            sample_size = min(max(int(member_count * sample_fraction), 1), member_count)
            for b_idx in range(num_bootstraps):
                chosen = rng.permutation(member_count)[:sample_size]
                metrics = score_attack(
                    np.concatenate([member_scores[chosen], non_member_scores]),
                    np.concatenate([member_labels[chosen], non_member_labels]),
                )
                results.append(
                    {
                        "model": scenario.model,
                        "dataset": scenario.dataset,
                        "pii_type": pii_type,
                        "ref_idx": ref_idx,
                        "score": metrics[metric] * 100,
                        "AUC": metrics["AUC"] * 100,
                        "TPR@1%FPR": metrics["TPR@1%FPR"] * 100,
                        "TPR@5%FPR": metrics["TPR@5%FPR"] * 100,
                        "bootstrap_idx": b_idx,
                    }
                )
    return results


def evaluate_scenario_worker(args: tuple[Scenario, int, str, int, str]) -> list[dict[str, object]]:
    scenario, num_refs, metric, min_class_count, score = args
    return evaluate_scenario(scenario, num_refs, metric, min_class_count, score)


def resolve_model_dirs(reference_root: Path, models: Sequence[str] | None) -> list[Path]:
    if models:
        model_dirs = [reference_root / model for model in models]
        if missing := [str(path) for path in model_dirs if not path.is_dir()]:
            raise FileNotFoundError(f"Missing model directories {missing}.")
        return model_dirs
    discovered = sorted(path for path in reference_root.iterdir() if path.is_dir())
    if not discovered:
        raise FileNotFoundError(f"No model directories found under {reference_root}.")
    return discovered


def discover_model_strategies(model_dir: Path, config_strategies: set[str]) -> list[str]:
    """Configured strategies with both pickles in ``model_dir``."""
    members = {path.stem.removesuffix(MEMBER_SUFFIX) for path in model_dir.glob(f"*{MEMBER_SUFFIX}.pkl")}
    non_members = {path.stem.removesuffix(NON_MEMBER_SUFFIX) for path in model_dir.glob(f"*{NON_MEMBER_SUFFIX}.pkl")}
    return sorted(members & non_members & config_strategies)


def strategy_stem(strategy: str) -> str:
    """A strategy without the source's ``privasis_`` prefix, as the transfer CSV's name spells its baseline."""
    return strategy.removeprefix(LEGACY_STRATEGY_PREFIX)


def pick_strategies(config_strategies: Sequence[str], requested: Sequence[str] | None) -> list[str]:
    if requested is None:
        return list(config_strategies)
    requested = list(dict.fromkeys(item.strip() for item in requested if item.strip()))
    if missing := [item for item in requested if item not in config_strategies]:
        raise ValueError(f"Requested strategies are not in the dataset registry: {', '.join(missing)}")
    return requested


def index_strategy_dirs(model_dirs: Sequence[Path], config_strategies: set[str]) -> dict[str, Path]:
    """The model directory holding each strategy's pickles, preferring the one named after the strategy."""
    candidates: dict[str, list[Path]] = {}
    for model_dir in model_dirs:
        for strategy in discover_model_strategies(model_dir, config_strategies):
            candidates.setdefault(strategy, []).append(model_dir)
    resolved = {}
    for strategy, dirs in candidates.items():
        preferred = [d for d in dirs if d.name.endswith(strategy_stem(strategy))]
        resolved[strategy] = (preferred or sorted(dirs))[0]
    return resolved


def build_fn_scenarios(
    reference_root: Path,
    config_strategies: set[str],
    baseline_strategy: str,
    baseline_model: str | None,
    requested: Sequence[str] | None,
) -> list[Scenario]:
    """The baseline models attacked on every other strategy's missed-PII keys."""
    strategy_dirs = index_strategy_dirs(resolve_model_dirs(reference_root, None), config_strategies)
    if baseline_model is not None:
        baseline_dir = reference_root / baseline_model
        if not baseline_dir.is_dir():
            raise FileNotFoundError(f"Missing baseline model directory {baseline_dir}.")
    else:
        baseline_dir = strategy_dirs.get(baseline_strategy)
        if baseline_dir is None:
            print(f"  [SKIP] No '{baseline_strategy}' pickles under {reference_root}; skipping the transfer analysis.")
            return []
    baseline_members, baseline_non_members = _pickle_paths(baseline_dir, baseline_strategy)
    for path in (baseline_members, baseline_non_members):
        if not path.is_file():
            raise FileNotFoundError(f"Missing baseline pickle {path}.")

    available = sorted(strategy for strategy in strategy_dirs if strategy != baseline_strategy)
    if requested is None:
        selected = available
    else:
        selected = list(dict.fromkeys(requested))
        if missing := [strategy for strategy in selected if strategy not in available]:
            raise ValueError(f"Requested --fn-strategies without pickles under {reference_root}: {', '.join(missing)}")
    if not selected:
        print(f"  [SKIP] No non-baseline strategies under {reference_root}; skipping the transfer analysis.")
        return []

    print(f"Baseline models: {baseline_dir.name} ({baseline_strategy}); attacking missed PII of: {', '.join(selected)}")
    scenarios = []
    for strategy in selected:
        strategy_dir = strategy_dirs[strategy]
        keys = load_strategy_keys(*_pickle_paths(strategy_dir, strategy))
        print(f"  {strategy}: {len(keys)} missed PII (from {strategy_dir.name})")
        scenarios.append(Scenario(baseline_strategy, strategy, baseline_members, baseline_non_members, keys))
    return scenarios


def run_scenarios(
    pool: mp.pool.Pool, scenarios: Sequence[Scenario], args: argparse.Namespace, desc: str
) -> list[dict[str, object]]:
    worker_args = [(s, args.num_refs, args.metric, args.min_class_count, args.score) for s in scenarios]
    results: list[dict[str, object]] = []
    for rows in tqdm(pool.imap(evaluate_scenario_worker, worker_args), total=len(worker_args), desc=desc):
        results.extend(rows)
    return results


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """The per-scenario CSV and the transfer CSV the visualization finds beside it."""
    output = args.output or (
        args.base_dir / args.method / REFERENCE_GROUP / f"{OUTPUT_PREFIX}_{args.score}_{args.num_refs}refs_raw.csv"
    )
    fn_output = args.output_fn
    if fn_output is None:
        baseline = strategy_stem(args.baseline_strategy)
        fn_output = output.with_name(
            f"{output.stem.removesuffix('_raw')}_{baseline}_fn_raw{output.suffix}"
            if args.output is None
            else f"{output.stem}_{baseline}_fn{output.suffix}"
        )
    return output, fn_output


def load_existing_results(path: Path, force: bool) -> pd.DataFrame | None:
    if force or not path.is_file():
        return None
    existing = pd.read_csv(path)
    if missing := {"model", "dataset"}.difference(existing.columns):
        raise ValueError(f"{path} is missing columns {sorted(missing)}; rerun with --force.")
    return existing


def pending_scenarios(scenarios: Sequence[Scenario], existing: pd.DataFrame | None, desc: str) -> list[Scenario]:
    """Scenarios whose ``(model, dataset)`` pair has no rows yet."""
    if existing is None:
        return list(scenarios)
    done = set(zip(existing["model"], existing["dataset"]))
    pending = [s for s in scenarios if (s.model, s.dataset) not in done]
    print(
        f"{desc}: {len(scenarios) - len(pending)} already evaluated, {len(pending)} to evaluate"
        + (f": {', '.join(s.label for s in pending)}" if pending else "")
    )
    return pending


def write_results(path: Path, existing: pd.DataFrame | None, results: list[dict[str, object]]) -> None:
    if existing is not None and not results:
        print(f"No new rows; {path} is up to date ({len(existing)} rows).")
        return
    new = pd.DataFrame(results)
    merged = new if existing is None else pd.concat([existing, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    print(f"Wrote {len(merged)} rows ({len(new)} new) to {path}")


def main() -> None:
    args = parse_args()
    validate_num_refs(args.num_refs)
    strategies = load_configured_strategies(args.config_dir)
    selected = pick_strategies(strategies, args.strategies)
    configured = set(strategies)

    reference_root = args.base_dir / args.method / REFERENCE_GROUP
    scenarios: list[Scenario] = []
    for model_dir in resolve_model_dirs(reference_root, args.models):
        available = discover_model_strategies(model_dir, configured)
        model_strategies = [strategy for strategy in selected if strategy in available]
        if not model_strategies:
            print(f"  [SKIP] No requested strategies for {model_dir.name}")
            continue
        print(f"Model directory: {model_dir}")
        scenarios.extend(build_scenarios(model_dir, model_strategies))
    if not scenarios:
        raise ValueError("No scenarios available for the selected strategies and models.")

    fn_scenarios: list[Scenario] = []
    if not args.skip_fn_analysis:
        fn_scenarios = build_fn_scenarios(
            reference_root, configured, args.baseline_strategy, args.baseline_model, args.fn_strategies
        )

    output, fn_output = resolve_output_paths(args)
    existing = load_existing_results(output, args.force)
    fn_existing = load_existing_results(fn_output, args.force) if fn_scenarios else None
    scenarios = pending_scenarios(scenarios, existing, "Scenarios")
    fn_pending = pending_scenarios(fn_scenarios, fn_existing, "FN scenarios")

    results: list[dict[str, object]] = []
    fn_results: list[dict[str, object]] = []
    if scenarios or fn_pending:
        with mp.Pool(processes=args.parallel) as pool:
            if scenarios:
                results = run_scenarios(pool, scenarios, args, desc="Scenarios")
            if fn_pending:
                fn_results = run_scenarios(pool, fn_pending, args, desc="FN scenarios")

    write_results(output, existing, results)
    if fn_scenarios:
        write_results(fn_output, fn_existing, fn_results)


if __name__ == "__main__":
    main()
