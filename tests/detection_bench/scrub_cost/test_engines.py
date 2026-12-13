import csv

import pytest

from src.detection_bench.scrub_cost import engines as e
from src.detection_bench.scrub_cost import pooling as c

CHARS = {benchmark: 1000.0 for benchmark in c.BENCHMARKS}
# Deliberately lopsided: the cheap corpus holds most documents, so a rate pooled over a flat sample and a
# rate weighted by the real document counts cannot accidentally agree.
DOCUMENTS = {benchmark: (1000 if benchmark == 'nemotron_test' else 10) for benchmark in c.BENCHMARKS}
COLUMNS = ('output_path', 'elapsed_s', 'n_done', 'job_id', 'task_id', 'cache_key')


def write_runs(tmp_path, rows):
    path = tmp_path / 'runs.csv'
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(dict(zip(COLUMNS, row)) for row in rows)
    return path


def sweep(tree, tag, *, seconds, documents, key):
    """One run per benchmark, so the measurement covers the whole report."""
    root = f'data/detection_bench/scrubbed/{tree}/' if tree else 'data/detection_bench/scrubbed/'
    return [
        (f'{root}{benchmark}/documents.{tag}.jsonl', seconds, documents, str(index), '0', key)
        for index, benchmark in enumerate(c.BENCHMARKS)
    ]


def test_a_rate_is_weighted_by_the_real_document_counts(tmp_path):
    """A flat sample over corpora of wildly different sizes must not report its own flat mix."""
    runs = write_runs(tmp_path, sweep('', 'piiranha', seconds=100.0, documents=10, key='piiranha:w256'))
    rate = e.rates_for(runs, CHARS, DOCUMENTS, rows=[c.Row('piiranha', 'Piiranha', '')])[('piiranha', c.TRANSFORMERS)]
    assert rate.seconds_per_document == 10.0


def test_a_partial_sweep_is_dropped_rather_than_extrapolated(tmp_path):
    """The benchmarks a run missed are exactly the ones a weight cannot stand in for."""
    rows = sweep('', 'piiranha', seconds=100.0, documents=10, key='piiranha:w256')[:-1]
    runs = write_runs(tmp_path, rows)
    assert e.rates_for(runs, CHARS, DOCUMENTS, rows=[c.Row('piiranha', 'Piiranha', '')]) == {}


def test_the_speedup_pairs_the_two_engines_of_one_system(tmp_path):
    rows = [
        *sweep('', 'privasis_cleaner_replace', seconds=1000.0, documents=10, key='privasis:transformers'),
        *sweep('', 'privasis_cleaner_replace', seconds=100.0, documents=10, key='privasis:vllm:replace'),
    ]
    row = c.Row('privasis_cleaner_replace', 'Privasis Cleaner 0.6B', c.REWRITER_TRACK)
    rates = e.rates_for(write_runs(tmp_path, rows), CHARS, DOCUMENTS, rows=[row])
    comparison, = e.compare(rates, protocol=e.FULL, rows=[row])
    assert comparison.speedup == 10.0
    assert comparison.cross_protocol is False


def test_a_sample_paired_against_a_full_pass_is_flagged(tmp_path):
    """Production vs re-timed both cover the corpus and pair cleanly; a sample against a full pass does not."""
    row = c.Row('anonymizer_0_6b', 'Anonymizer 0.6B', c.REWRITER_TRACK)
    rows = [
        *sweep('_cost_timing_transformers', 'anonymizer_0_6b', seconds=1000.0, documents=10, key='a:transformers'),
        *sweep('', 'anonymizer_0_6b', seconds=100.0, documents=10, key='a:vllm'),
    ]
    runs = write_runs(tmp_path, rows)
    full = e.rates_for(runs, CHARS, DOCUMENTS, rows=[row], protocol=e.FULL)
    sampled = e.rates_for(runs, CHARS, DOCUMENTS, rows=[row], protocol=c.SAMPLED)
    comparison, = e.compare(sampled, protocol=c.SAMPLED, rows=[row], fallback=full)
    assert comparison.speedup == 10.0
    assert comparison.cross_protocol is True


def test_a_protocol_that_never_saw_a_row_does_not_reprint_the_fallback(tmp_path):
    """Borrowing BOTH engines would republish the full-population numbers under a sampled heading."""
    row = c.Row('anonymizer_0_6b', 'Anonymizer 0.6B', c.REWRITER_TRACK)
    runs = write_runs(tmp_path, sweep('', 'anonymizer_0_6b', seconds=100.0, documents=10, key='a:vllm'))
    full = e.rates_for(runs, CHARS, DOCUMENTS, rows=[row], protocol=e.FULL)
    assert e.compare({}, protocol=c.MATCHED, rows=[row], fallback=full) == []


def test_openpipes_two_modes_report_one_generation(tmp_path):
    """Detection and replacement are the same two generations, so the replace row borrows and says so."""
    rows = sweep('', 'openpipe', seconds=100.0, documents=10, key='openpipe:vllm')
    radar = c.Row('openpipe_radar', 'OpenPipe', c.REWRITER_TRACK, shares_timing_with='openpipe')
    rates = e.rates_for(write_runs(tmp_path, rows), CHARS, DOCUMENTS, rows=[radar])
    borrowed = e.rate_for(radar, c.VLLM, rates)
    assert borrowed is not None
    assert borrowed.borrowed_from == 'openpipe'
    assert borrowed.seconds_per_document == rates[('openpipe', c.VLLM)].seconds_per_document


def test_drift_reports_the_sample_against_the_corpus(tmp_path):
    """The systems measured both ways are the control on every sample-only row."""
    full = {('openpipe', c.VLLM): e.Rate(0.10, 172034, 7, c.RETIMED, 1)}
    sample = {('openpipe', c.VLLM): e.Rate(0.12, 924, 7, c.MATCHED, 1)}
    assert e.drift(full, sample) == pytest.approx({('openpipe', c.VLLM): 1.2})
    assert e.drift(full, {('piiranha', c.TRANSFORMERS): sample[('openpipe', c.VLLM)]}) == {}


REFERENCE = {
    'nemotron_test': 2.0625, 'pii_masking_300k_validation': 1.5125, 'redact_full': 21.676,
    'spy_legal': 7.669, 'spy_medical': 6.331, 'privasis_zero_hard': 15.88,
    'privasis_zero_vanilla': 27.375,
}
CORPUS = {
    'nemotron_test': 100000, 'pii_masking_300k_validation': 47728, 'redact_full': 13427,
    'spy_legal': 4197, 'spy_medical': 4491, 'privasis_zero_hard': 1149, 'privasis_zero_vanilla': 1042,
}


def test_cost_share_is_clock_not_documents():
    """REDACT is 8 % of the documents and 43 % of the time; picking benchmarks by count would pick wrong."""
    shares = e.cost_share(REFERENCE, CORPUS)
    assert shares['redact_full'] == pytest.approx(0.43, abs=0.01)
    assert CORPUS['redact_full'] / sum(CORPUS.values()) == pytest.approx(0.08, abs=0.01)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_extrapolation_recovers_a_uniform_slowdown_exactly():
    """A model uniformly 3x the reference must come back as 3x the reference's corpus rate."""
    measured = {b: rate * 3.0 for b, rate in REFERENCE.items() if b in ('nemotron_test', 'redact_full')}
    rate, within = e.extrapolate_seconds_per_document(measured, REFERENCE, CORPUS)
    reference_rate, _ = e.extrapolate_seconds_per_document(REFERENCE, REFERENCE, CORPUS)
    assert rate == pytest.approx(reference_rate * 3.0)
    assert within == pytest.approx(0.735, abs=0.005)


def test_a_full_sweep_needs_no_carry_over():
    """With every benchmark measured, the result is just the mix-matched rate and the share is 1."""
    rate, within = e.extrapolate_seconds_per_document(REFERENCE, REFERENCE, CORPUS)
    assert within == pytest.approx(1.0)
    assert rate == pytest.approx(sum(REFERENCE[b] * CORPUS[b] for b in CORPUS) / sum(CORPUS.values()))


def test_the_carried_over_benchmarks_still_move_the_total():
    """A slowdown seen only on the cheap corpus must not be silently applied as if it were measured."""
    measured = {'nemotron_test': REFERENCE['nemotron_test'] * 5.0}
    rate, within = e.extrapolate_seconds_per_document(measured, REFERENCE, CORPUS)
    assert within == pytest.approx(0.305, abs=0.005)
    assert rate == pytest.approx(e.extrapolate_seconds_per_document(REFERENCE, REFERENCE, CORPUS)[0] * 5.0)


def test_extrapolation_refuses_a_model_sharing_no_benchmark():
    with pytest.raises(ValueError, match='no benchmark was measured'):
        e.extrapolate_seconds_per_document({'other': 1.0}, REFERENCE, CORPUS)


def test_a_same_draw_factor_reference_keeps_the_draw_difference_out():
    """The 0.6B costs 21.7 s/doc on REDACT in one draw and 13.2 in another; a cross-draw factor invents a
    40 % slowdown on the benchmark carrying 43 % of the clock."""
    other_draw = {**REFERENCE, 'redact_full': 13.167, 'nemotron_test': 2.023}
    # A model genuinely identical to the reference, timed on the other draw.
    measured = {b: other_draw[b] for b in ('nemotron_test', 'redact_full')}
    naive, _ = e.extrapolate_seconds_per_document(measured, REFERENCE, CORPUS)
    honest, within = e.extrapolate_seconds_per_document(
        measured, REFERENCE, CORPUS, factor_reference=other_draw
    )
    baseline, _ = e.extrapolate_seconds_per_document(REFERENCE, REFERENCE, CORPUS)
    assert honest == pytest.approx(baseline)
    assert naive < baseline * 0.8
    assert within == pytest.approx(0.735, abs=0.005)
