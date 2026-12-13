"""Evaluate source selections without rerunning scrubbers.

    python -m src.detection_bench.commands.eval_selection --limit 100
    python -m src.detection_bench.commands.eval_selection --workers 4
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import selection, replacement
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES


def evaluate_paths(paths, *, workers=4, **kwargs):
    started = perf_counter()
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(selection.evaluate_file, path, **kwargs): path for path in sorted(paths)}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                result = job.result()
                results.append(result)
                print(f"{i}/{len(jobs)} {jobs[job]}: {result['records']}; recovery={result['recovery']}", flush=True)
            except Exception as error:
                errors.append((str(jobs[job]), str(error)))
                print(f"FAILED {jobs[job]}: {error}", flush=True)
    if errors:
        raise RuntimeError(f"Evaluation failed: {errors}")
    print(f"Evaluated or loaded {len(results)} files in {perf_counter() - started:.1f}s with {workers} workers.", flush=True)
    return sorted(results, key=lambda r: (r['benchmark'], r['scrubber']))


def entity_summary_frame(results):
    """Primary CLI scores, with the same no-gold exclusion as the notebook."""
    rows = []
    for result in results:
        with gzip.open(result['records_path'], 'rt') as stream:
            counts = [json.loads(line)['counts'] for line in stream]
        scores = replacement.aggregate(counts)
        for level in selection.LEVELS:
            scores[f'gold_{level}'] = sum(c[f'{level}_tp'] + c[f'{level}_fn'] for c in counts)
        rows.append(dict(benchmark=result['benchmark'], scrubber=result['scrubber'],
                         documents=len(counts), kinds=result['header']['kinds'],
                         incomplete_gold=result['benchmark'] in selection.SINGLE_PERSON_BENCHMARKS,
                         scoring_policy=result['header']['scoring_policy'], **scores))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["selection", "replacement"], default="selection")
    parser.add_argument("--scoring-policy", choices=["exact_interval", "entity_replacement", "mask_coverage"], default="exact_interval")
    parser.add_argument("--limit", type=int, help="First N records per file; separate sample caches")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scrubber", action="append")
    parser.add_argument("--benchmark", action="append")
    parser.add_argument("--copy-threshold", type=float, default=selection.MASK_COVERAGE_COPY_THRESHOLD,
                        help=f"PII-RADAR candidate gate threshold (default: {selection.MASK_COVERAGE_COPY_THRESHOLD:g}); "
                             "replacements still require saved-output confirmation")
    parser.add_argument("--all-pii-types", action="store_true",
                        help="Score all surviving gold types instead of only each scrubber's supported types")
    parser.add_argument("--common-categories", action="store_true",
                        help="Use the category intersection of all selected systems")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "selection_eval")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.common_categories and args.all_pii_types:
        parser.error("--common-categories and --all-pii-types are mutually exclusive")
    if args.scoring_policy == "mask_coverage" and args.mode != "selection":
        parser.error("mask_coverage requires --mode selection")
    selection.tokenizer_info()
    wanted = set(args.scrubber or (set(FANCY_NAMES) - {"scrubadub", "presidio"}))
    if args.scoring_policy == "mask_coverage":
        from src.detection_bench.benchmarks.mask_coverage import included_system
        wanted = {system for system in wanted if included_system(system)}
    candidates = bench.benchmark_files() if not args.benchmark else bench.benchmark_files(args.benchmark)
    paths = [p for p in candidates if split_scrubbed_stem(p)[1] in wanted and bench.is_complete(p)]
    print(f"Scoring {len(paths)} complete files; limit={args.limit}; tokenizer={selection.tokenizer_info()}", flush=True)
    results = evaluate_paths(paths, workers=args.workers, limit=args.limit,
                             copy_threshold=args.copy_threshold, force=args.force,
                             supported_types_only=not args.all_pii_types, mode=args.mode, scoring_policy=args.scoring_policy,
                             kinds=replacement.common_categories(wanted) if args.common_categories else None,
                             scope_systems=sorted(wanted) if args.common_categories else ())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = "full" if args.limit is None else f"sample{args.limit}"
    if args.all_pii_types:
        tag += ".all_types"
    if args.common_categories:
        tag += ".common_categories"
    tag += "." + args.mode + "." + args.scoring_policy
    frame = (entity_summary_frame(results) if args.scoring_policy == "entity_replacement"
             else selection.summary_frame(results))
    frame.to_csv(args.output_dir / f"{tag}.csv", index=False)
    pairs = []
    for result in ([] if args.scoring_policy == "mask_coverage" else results):
        baseline = next((r for r in results if r["benchmark"] == result["benchmark"]
                         and r["scrubber"] == "privacy_filter"), None)
        if baseline is not None and result is not baseline:
            pair = (replacement.shared_population([baseline, result])[0]
                    if args.scoring_policy == "entity_replacement" else selection.paired_frame(baseline, result))
            pairs.append(pair.assign(comparison=f"privacy_filter vs {result['scrubber']}"))
    if pairs:
        pd.concat(pairs, ignore_index=True).to_csv(args.output_dir / f"{tag}.paired.csv", index=False)
    print(f"Wrote {args.output_dir / (tag + '.csv')}", flush=True)


if __name__ == "__main__":
    main()
