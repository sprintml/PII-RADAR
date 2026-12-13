"""Execute rewriter notebook cells with the installed IPython, saving each cell's outputs.

No kernel download or optional nbconvert dependency is needed. Smoke runs write an
executed copy under outputs/detection_bench/; a full run updates only benchmark_rewriter_eval.ipynb.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--benchmarks', nargs='+')
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ['BENCHMARK_REWRITER_WORKERS'] = str(args.workers)
    if args.limit is not None:
        os.environ['BENCHMARK_REWRITER_LIMIT'] = str(args.limit)
    else:
        os.environ.pop('BENCHMARK_REWRITER_LIMIT', None)
    if args.benchmarks:
        os.environ['BENCHMARK_REWRITER_BENCHMARKS'] = ','.join(args.benchmarks)
    source = ROOT / 'notebooks/archive/benchmark_rewriter_eval_pre_unification_2026-09-24.ipynb'
    target = source if args.limit is None else ROOT / f'outputs/detection_bench/benchmark_rewriter_sample{args.limit}.executed.ipynb'
    target.parent.mkdir(parents=True, exist_ok=True)
    notebook = json.loads(source.read_text())
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    shell = InteractiveShell.instance()
    for number, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        print(f'{datetime.now(timezone.utc).isoformat()} starting cell {number}', flush=True)
        cell['execution_count'] = shell.execution_count
        with capture_output() as captured:
            result = shell.run_cell(''.join(cell['source']), store_history=True)
        outputs = []
        for name, value in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if value:
                outputs.append(dict(output_type='stream', name=name, text=value.splitlines(keepends=True)))
        for display in captured.outputs:
            outputs.append(dict(output_type='display_data', data=display.data, metadata=display.metadata))
        cell['outputs'] = outputs
        temporary = target.with_suffix('.executing.ipynb')
        temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
        temporary.replace(target)
        if not result.success:
            print(captured.stdout, captured.stderr, flush=True)
            raise RuntimeError(f'Notebook cell {number} failed; saved {target}') from (result.error_in_exec or result.error_before_exec)
    print(f'Completed {target}', flush=True)


if __name__ == '__main__':
    main()
