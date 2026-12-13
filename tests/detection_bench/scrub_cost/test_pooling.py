import csv

import pytest

from src.detection_bench.scrub_cost import pooling as c

CHARS = {benchmark: 1000.0 for benchmark in c.BENCHMARKS}
COLUMNS = ('output_path', 'elapsed_s', 'n_done', 'job_id', 'task_id')


def write_runs(tmp_path, rows):
    path = tmp_path / 'runs.csv'
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(dict(zip(COLUMNS, row)) for row in rows)
    return path


def out(benchmark, tag, shard=None, timing=False):
    root = f'data/detection_bench/scrubbed/{c.TIMING_ROOT}/' if timing else 'data/detection_bench/scrubbed/'
    if shard is None:
        return f'{root}{benchmark}/documents.{tag}.jsonl'
    return f'{root}{benchmark}/shards/documents.{tag}.{shard[0]}-of-{shard[1]}.jsonl'


def test_concurrent_processes_share_one_card(tmp_path):
    """Thirteen shards of one slurm task ran at once, so the card was busy for the longest of them."""
    rows = [(out('nemotron_test', 'radar_final', (index, 13)), 100.0 + index, 10, '1', '0') for index in range(13)]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)['radar_final']
    assert pooled.gpu_seconds == 112.0
    assert pooled.documents == 130
    assert pooled.max_concurrency == 13


def test_separate_tasks_each_get_their_own_card(tmp_path):
    """The Privasis 4B shards are one slurm task each, so their seconds add up."""
    rows = [
        (out('nemotron_test', 'privasis_cleaner_4b_replace', (0, 2)), 100.0, 10, '1', '0'),
        (out('nemotron_test', 'privasis_cleaner_4b_replace', (1, 2)), 60.0, 10, '1', '1'),
    ]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)['privasis_cleaner_4b_replace']
    assert pooled.gpu_seconds == 160.0
    assert pooled.documents == 20
    assert pooled.max_concurrency == 1


def test_retimed_runs_supersede_the_tags_own_outputs(tmp_path):
    """A tag re-timed into the timing tree is read from there alone, never pooled with the old protocol."""
    rows = [
        (out('nemotron_test', 'radar_final'), 900.0, 100, '1', '0'),
        (out('nemotron_test', 'radar_final', timing=True), 300.0, 100, '2', '0'),
        (out('spy_legal', 'radar_final'), 500.0, 50, '1', '1'),
    ]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)['radar_final']
    assert pooled.gpu_seconds == 300.0
    assert pooled.benchmarks == frozenset({'nemotron_test'})


@pytest.mark.parametrize('output_path', [
    'data/detection_bench/scrubbed/external/mockaroo_world.radar_lora_2x.jsonl',
    'data/detection_bench/scrubbed/nemotron_test/documents.radar_lora8.jsonl',
    'data/detection_bench/ours/external/privasis_english.radar_lora_2x.jsonl',
    '',
])
def test_runs_outside_the_reported_set_are_ignored(tmp_path, output_path):
    assert c.pool_runs(write_runs(tmp_path, [(output_path, 10.0, 1, '1', '0')]), CHARS) == {}


def test_a_run_with_no_recovered_elapsed_time_is_ignored(tmp_path):
    rows = [(out('spy_legal', 'piiranha'), '', 10, '1', '0'), (out('spy_legal', 'piiranha'), 5.0, 10, '2', '0')]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)['piiranha']
    assert (pooled.gpu_seconds, pooled.documents) == (5.0, 10)


def test_rates_pool_over_benchmarks(tmp_path):
    rows = [
        (out('spy_legal', 'piiranha'), 10.0, 100, '1', '0'),
        (out('spy_medical', 'piiranha'), 30.0, 100, '1', '1'),
    ]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)['piiranha']
    assert pooled.seconds_per_document == pytest.approx(0.2)
    assert pooled.kchars_per_second == pytest.approx(200 * 1000.0 / 40.0 / 1000.0)


def test_a_retimed_tag_is_flagged(tmp_path):
    rows = [
        (out('nemotron_test', 'openpipe', timing=True), 300.0, 100, '2', '0'),
        (out('nemotron_test', 'openpipe_radar'), 900.0, 100, '1', '0'),
    ]
    pooled = c.pool_runs(write_runs(tmp_path, rows), CHARS)
    assert pooled['openpipe'].retimed is True
    assert pooled['openpipe_radar'].retimed is False


def test_openpipe_radar_reads_the_retimed_detection_run():
    """Detection and replacement are the same two generations, so the replace row reports the shared re-timing."""
    detect = c.Pooled(gpu_seconds=300.0, documents=100, protocol=c.RETIMED)
    radar = c.Pooled(gpu_seconds=900.0, documents=100, protocol=c.PRODUCTION)
    row = c.ROW_BY_TAG['openpipe_radar']
    assert row.shares_timing_with == 'openpipe'
    assert c.timing_for(row, {'openpipe': detect, 'openpipe_radar': radar}) is detect


def test_the_reference_reports_the_retiming_of_the_checkpoint_it_shares_a_model_with(tmp_path):
    """`pii_radar` was never timed: it borrows `radar_final`'s re-timing, which must be pooled for it."""
    row = c.ROW_BY_TAG[c.REFERENCE_TAG]
    assert row.shares_timing_with == c.REFERENCE_TIMING_TAG
    assert c.REFERENCE_TIMING_TAG in c.REPORTED_TAGS
    runs = write_runs(tmp_path, [(out('nemotron_test', c.REFERENCE_TIMING_TAG, timing=True), 300.0, 100, '1', '0')])
    pooled = c.timing_for(row, c.pool_runs(runs, CHARS))
    assert pooled is not None and pooled.retimed and pooled.gpu_seconds == 300.0


def test_a_rows_own_retiming_beats_the_shared_one():
    detect = c.Pooled(gpu_seconds=300.0, documents=100, protocol=c.RETIMED)
    radar = c.Pooled(gpu_seconds=310.0, documents=100, protocol=c.RETIMED)
    assert c.timing_for(c.ROW_BY_TAG['openpipe_radar'], {'openpipe': detect, 'openpipe_radar': radar}) is radar


def test_without_any_retiming_a_row_reports_its_own_production_runs():
    detect = c.Pooled(gpu_seconds=300.0, documents=100)
    radar = c.Pooled(gpu_seconds=900.0, documents=100)
    assert c.timing_for(c.ROW_BY_TAG['openpipe_radar'], {'openpipe': detect, 'openpipe_radar': radar}) is radar
    assert c.timing_for(c.ROW_BY_TAG['openpipe_radar'], {'openpipe': detect}) is None


def test_a_sampled_tree_never_reaches_a_published_rate(tmp_path):
    """The sampling jobs write beside the re-timings; only the full-population trees may be quoted."""
    rows = [
        ('data/detection_bench/scrubbed/nemotron_test/documents.piiranha.jsonl', 100.0, 1000, '1', '0'),
        ('data/detection_bench/scrubbed/_cost_timing_transformers/nemotron_test/documents.piiranha.jsonl', 900.0, 100, '2', '0'),
    ]
    runs = write_runs(tmp_path, rows)
    assert c.pool_runs(runs, CHARS, tags={'piiranha'})['piiranha'].seconds_per_document == 0.1
    sampled = c.pool_runs(runs, CHARS, tags={'piiranha'}, protocols=c.SAMPLE_PROTOCOLS)['piiranha']
    assert sampled.seconds_per_document == 9.0
    assert sampled.protocol == c.SAMPLED


def test_the_matched_trees_are_one_protocol_across_both_engines(tmp_path):
    """Both engines' matched trees must pool together, or a speed-up would compare two populations."""
    root = 'data/detection_bench/scrubbed'
    path = tmp_path / 'runs.csv'
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow((*COLUMNS, 'cache_key'))
        for tree, seconds, key in (
            ('_cost_timing_matched_transformers/', 90.0, 'a:transformers'),
            ('_cost_timing_matched_vllm/', 10.0, 'a:vllm'),
            ('', 50.0, 'a:vllm'),
            ('_cost_timing/', 30.0, 'a:transformers'),
        ):
            writer.writerow((f'{root}/{tree}spy_legal/documents.anonymizer_4b.jsonl', seconds, 10, '1', '0', key))
    matched = c.pool_by_benchmark(path, CHARS, tags={'anonymizer_4b'}, protocols=frozenset({c.MATCHED}))
    assert {key: entry.gpu_seconds for key, entry in matched.items()} == {
        ('anonymizer_4b', c.TRANSFORMERS, 'spy_legal'): 90.0,
        ('anonymizer_4b', c.VLLM, 'spy_legal'): 10.0,
    }
    full = c.pool_by_benchmark(path, CHARS, tags={'anonymizer_4b'})
    assert {key: entry.protocol for key, entry in full.items()} == {
        ('anonymizer_4b', c.VLLM, 'spy_legal'): c.PRODUCTION,
        ('anonymizer_4b', c.TRANSFORMERS, 'spy_legal'): c.RETIMED,
    }
