"""The command-line entry point: input formats, the sweep flag, and that it imports no training stack."""

import json
import subprocess
import sys

import pytest

from tests.iclr_eval.builders import complete_gold_rows, document, needs_pinned_icu, pd, targets, write_jsonl  # skips without the iclr-eval extra
from src.edit_regen.iclr_eval.cli import extraction, main, read_records
from tests.support.paths import REPO_ROOT, SRC_DIR

EXAMPLES = SRC_DIR / 'iclr_eval' / 'examples'
COMMANDS = ('masking', 'shape', 'extraction')
needs_examples = pytest.mark.skipif(
    not all((EXAMPLES / f'{command}.jsonl').exists() for command in COMMANDS),
    reason='upstream regen_iclr_eval v0.2.0 shipped an empty examples/ directory; '
           f'{EXAMPLES}/{{masking,shape,extraction}}.jsonl are absent',
)


# Upstream, this test ran the CLI from the built wheel, from /tmp, under `-I`, with
# the sibling `scripts` package blocked, to prove the standalone package did not
# reach back into the pii_masker checkout it was extracted from. In this repo the
# meaningful property is that the evaluator stays a CPU-only, model-free island:
# running the CLI must not import pii_masker/scripts or the training stack (torch,
# transformers), plotting (matplotlib) or IPython. The CLI is run as
# `python -m src.edit_regen.iclr_eval.cli` (via runpy) from the repo root, under
# `-I` so PYTHONPATH and user site-packages cannot leak in, with those imports
# blocked by a meta-path finder.
BLOCKED_IMPORTS_SCRIPT = '''
import importlib.abc, runpy, sys
BLOCKED = ('pii_masker', 'scripts', 'torch', 'transformers', 'matplotlib', 'IPython')
class BlockSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise RuntimeError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, BlockSource())
sys.path.insert(0, sys.argv[1])
sys.argv = ['src.edit_regen.iclr_eval.cli', *sys.argv[2:]]
runpy.run_module('src.edit_regen.iclr_eval.cli', run_name='__main__', alter_sys=True)
'''


def run_cli_with_blocked_imports(command, input_path, output):
    subprocess.run([sys.executable, '-I', '-c', BLOCKED_IMPORTS_SCRIPT, str(REPO_ROOT), command,
                    '--input', str(input_path), '--output', str(output)],
                   cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'complete'


@needs_examples
@needs_pinned_icu
def test_no_source_checkout_imports(tmp_path):
    for command in COMMANDS:
        run_cli_with_blocked_imports(command, EXAMPLES / f'{command}.jsonl', tmp_path / command)


@needs_pinned_icu
def test_cli_blocked_imports_on_synthetic_inputs(tmp_path):
    # Not upstream: the same isolation check as above, but on this module's own
    # synthetic rows, so it runs although upstream shipped no examples/.
    inputs = {
        'masking': [document(regen_copy_probabilities=[[0, 10, .9]])],
        'shape': [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org',
                       profiles=[{'email': 'anna@northwind.org'}])],
        'extraction': targets(),
    }
    for command, rows in inputs.items():
        path = tmp_path / f'{command}.jsonl'
        write_jsonl(path, rows)
        run_cli_with_blocked_imports(command, path, tmp_path / command)


def test_parquet_boolean_and_nested_input(tmp_path):
    rows = targets()
    path = tmp_path / 'targets.parquet'
    pd.DataFrame(rows).to_parquet(path, index=False)
    got = read_records(path)
    assert len(extraction(got)['fnr']) > 0


@needs_pinned_icu
def test_cli_masking_sweep_pools_and_blanks(tmp_path):
    path = tmp_path / 'masking.jsonl'
    write_jsonl(path, complete_gold_rows())
    main(['masking', '--input', str(path), '--output', str(tmp_path / 'out'), '--sweep'])
    metrics = pd.read_csv(tmp_path / 'out' / 'metrics.csv')
    sweep = pd.read_csv(tmp_path / 'out' / 'sweep.csv')
    assert 'complete_gold' in set(metrics.benchmark) and 'complete_gold' in set(sweep.benchmark)
    assert metrics.loc[metrics.benchmark.eq('spy_legal'), 'token_precision_micro'].notna().all()
    spy = sweep[sweep.benchmark.eq('spy_legal')]
    assert spy.token_precision_micro.isna().all() and spy.span_strict_recall_micro.notna().all()
