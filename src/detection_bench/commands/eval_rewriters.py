"""Run the notebook's cached rewriter evaluation without a notebook kernel."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.detection_bench.benchmarks import rewriter_eval as rw
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--benchmarks', nargs='+', default=EVAL_BENCHMARK_NAMES)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    results, inventory = rw.evaluate_paths(workers=args.workers, limit=args.limit,
                                           benchmarks=args.benchmarks, force=args.force)
    reports = rw.build_reports(results, systems=sorted(inventory.scrubber.unique()))
    reports['inventory'] = inventory
    prefix = 'benchmark_rewriter' if args.limit is None else f'benchmark_rewriter_sample{args.limit}'
    paths = rw.write_reports(reports, prefix=prefix)
    manifest = OUTPUTS_DIR / f'{prefix}_manifest.json'
    manifest.write_text(json.dumps(dict(policy=rw.POLICY, limit=args.limit,
                                       files=[r['records_path'] for r in results]), indent=2) + '\n')
    print('\n'.join(str(p) for p in [*paths, manifest]), flush=True)


if __name__ == '__main__':
    main()
