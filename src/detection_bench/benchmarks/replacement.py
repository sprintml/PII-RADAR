"""Confirmed changed operations and comparisons on a shared verified population.

Alignment uses only source, output and operation evidence, never annotations.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from dataclasses import replace
from functools import lru_cache

import pandas as pd

from . import selection as s
from .registry import SINGLE_PERSON_BENCHMARKS


def canonicalize(spans):
    result = []
    for a, b in sorted(set(spans)):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return tuple(result)


def changed(original, replacement):
    # Whitespace-only changes do not count; non-whitespace characters are never normalized.
    return ''.join(original.split()) != ''.join(replacement.split()) and bool(original.strip())


def _gate_alignment(text, output, spans):
    """Exhaust ordered copied-context placements, retaining distinct success sets.

    Only whitespace at operation boundaries may vary. Original offsets survive.
    A representative output slice is retained when all alignments agree on success.
    """
    chunks = []
    previous = 0
    for a, b in spans:
        chunks.append(text[previous:a])
        previous = b
    chunks.append(text[previous:])
    cores = []
    for i, chunk in enumerate(chunks):
        core = chunk.lstrip() if i else chunk
        cores.append(core.rstrip() if i < len(spans) else core)

    def context_match(index, pos, *, search=False):
        # Equivalent to boundary-whitespace regex matching, without compiling
        # each document's (often very long) copied context into a regex.
        core = cores[index]
        leading = index > 0
        trailing = index < len(spans)
        start = pos
        if search:
            if not trailing:
                if not output.endswith(core):
                    return None
                literal_start = len(output) - len(core)
                if literal_start < pos:
                    return None
            elif core:
                literal_start = output.find(core, pos)
                if literal_start < 0:
                    return None
            else:
                literal_start = pos
            start = literal_start
            if leading:
                while start > pos and output[start - 1].isspace():
                    start -= 1
        cursor = start
        if leading:
            while cursor < len(output) and output[cursor].isspace():
                cursor += 1
        if not output.startswith(core, cursor):
            return None
        end = cursor + len(core)
        if trailing:
            while end < len(output) and output[end].isspace():
                end += 1
        elif end != len(output):
            return None
        return start, end

    states = 0

    @lru_cache(None)
    def visit(k, pos):
        nonlocal states
        states += 1
        if states > s.MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        if k == len(spans):
            return ((),) if pos == len(output) else ()
        found = {}
        a, b = spans[k]
        # Every possible next copied-context start, including deletion.
        search_pos = pos
        while search_pos <= len(output):
            match = context_match(k + 1, search_pos, search=True)
            if match is None:
                break
            end = match[0]
            search_pos = end + 1
            states += 1
            if states > s.MAX_ALIGNMENT_STATES:
                raise ValueError('alignment_budget')
            if k + 1 == len(spans) and match[1] != len(output):
                continue
            for rest in visit(k + 1, match[1]):
                operations = ((a, b, output[pos:end]),) + rest
                signature = canonicalize((x, y) for x, y, value in operations
                                         if changed(text[x:y], value))
                found.setdefault(signature, operations)
                if len(found) > 1:
                    return tuple(found.values())
        return tuple(found.values())

    first = context_match(0, 0)
    if first is None:
        return [], 'output_alignment_mismatch'
    try:
        matches = visit(0, first[1])
        return matches, '' if matches else 'output_alignment_mismatch'
    except (ValueError, RecursionError):
        return [], 'alignment_budget'


def _ledger_alignment(text, output, entries):
    states = 0

    @lru_cache(None)
    def visit(i, j, k):
        nonlocal states
        states += 1
        if states > s.MAX_ALIGNMENT_STATES:
            raise ValueError('alignment_budget')
        if k == len(entries):
            return ((),) if text[i:] == output[j:] else ()
        original, value = entries[k]['original'], entries[k]['replacement']
        found = {}
        start = text.find(original, i)
        while start >= 0 and start <= len(text):
            states += 1
            if states > s.MAX_ALIGNMENT_STATES:
                raise ValueError('alignment_budget')
            prefix = text[i:start]
            if output.startswith(prefix + value, j):
                for rest in visit(start + len(original), j + len(prefix) + len(value), k + 1):
                    operations = ((start, start + len(original), value),) + rest
                    signature = canonicalize((a, b) for a, b, v in operations if changed(text[a:b], v))
                    found.setdefault(signature, operations)
                    if len(found) > 1:
                        return tuple(found.values())
            start = text.find(original, start + 1)
        return tuple(found.values())
    try:
        matches = visit(0, 0, 0)
        return matches, '' if matches else 'ledger_replay_mismatch'
    except (ValueError, RecursionError):
        return [], 'alignment_budget'


def reconstruct_replacement(record, scrubber, *, copy_threshold=0.5):
    base = s.reconstruct(record, scrubber, copy_threshold=copy_threshold)
    text, output = record['text'], record['scrubbed_text']
    def estimated(reason):
        diff = (base if base.evidence == 'token_diff' else
                s.estimate_edits(text, output, record.get('language'), reason))
        return replace(diff, intervals=canonicalize(diff.intervals), reason=reason,
                       ledger_replay=base.ledger_replay)

    operations = []
    if s.uses_copy_gate(scrubber) and base.reason == 'invalid_radar_gate':
        return estimated(base.reason)
    if base.reason == 'no_operation_evidence' and text == output:
        return replace(base, intervals=(), verified=True, reason='', evidence='unchanged_output')
    if not any(key in record for key in s.LEDGERS) and not s.is_rewrite_scrubber(scrubber) and not s.MASK_RE.search(text):
        try:
            matches = s._mask_replay(text, output, replacement_mode=True)
        except ValueError:
            return estimated('alignment_budget')
        if len(matches) == 1:
            base = replace(base, intervals=matches[0], verified=True, reason='')
    if base.evidence == 'radar_source_gate':
        matches, failure = _gate_alignment(text, output, base.intervals)
        if len(matches) != 1:
            return estimated(failure or 'ambiguous_alignment')
        operations = matches[0]
    elif any(key in record for key in s.LEDGERS) and not s.is_anonymizer(scrubber):
        try:
            entries = s._ledger(record[next(key for key in s.LEDGERS if key in record)])
            matches, failure = _ledger_alignment(text, output, entries)
        except (ValueError, TypeError):
            return estimated('invalid_ledger')
        if len(matches) != 1:
            return estimated(failure or 'ambiguous_alignment')
        operations = matches[0]
        base = replace(base, verified=True, reason='', inserted_tokens=sum(
            len(s.source_tokens(value, record.get('language'))) for a, b, value in operations if a == b))
    elif base.verified:
        column = next((key for key in s.LEDGERS if key in record), None)
        if column:
            entries = s._ledger(record[column])
            if s.is_anonymizer(scrubber):
                mapping = {}
                for e in entries:
                    if e['original'] and e['original'] != e['replacement']:
                        mapping.setdefault(e['original'], e['replacement'])
                operations = [(a, b, mapping[text[a:b]]) for a, b in base.intervals]
            else:
                operations = [(a, b, e['replacement']) for (a, b), e in zip(base.intervals, entries)]
        else:
            operations = [(a, b, mask.group()) for (a, b), mask in
                          zip(base.intervals, s.MASK_RE.finditer(output))]
    else:
        return estimated(base.reason)
    intervals = canonicalize((a, b) for a, b, value in operations if changed(text[a:b], value))
    return replace(base, intervals=intervals, evidence='confirmed_replacement',
                   operations=tuple(operations),
                   unchanged_operations=sum(a < b and not changed(text[a:b], value) for a, b, value in operations))


def aggregate(documents):
    """Score only documents with supplied, surviving in-scope gold."""
    totals = Counter()
    macro = Counter()
    contributing = Counter()
    scored = excluded = 0
    for counts in documents:
        if not counts.get('char_tp', 0) + counts.get('char_fn', 0):
            excluded += 1
            continue
        scored += 1
        totals.update(counts)
        for level in s.LEVELS:
            tp, fp, fn = (counts.get(f'{level}_{key}', 0) for key in ('tp', 'fp', 'fn'))
            if tp + fp + fn:
                contributing[level] += 1
                macro[f'{level}_precision'] += tp / (tp + fp) if tp + fp else 0
                macro[f'{level}_recall'] += tp / (tp + fn) if tp + fn else 0
                macro[f'{level}_f1'] += 2 * tp / (2 * tp + fp + fn)
    result = {f'{key}_micro': value for key, value in s.rates(totals).items()}
    result.update(scored_documents=scored, excluded_no_gold_documents=excluded)
    for level in s.LEVELS:
        n = contributing[level]
        result[f'{level}_macro_documents'] = n
        for metric in ('precision', 'recall', 'f1'):
            key = f'{level}_{metric}'
            result[f'{key}_macro'] = macro[key] / n if n else math.nan
    return result


def shared_population(results, systems=None):
    """Caller supplies complete runs; sample caches are deliberately rejected."""
    systems = sorted(systems or {r['scrubber'] for r in results})
    rows, diagnostics = [], []
    for benchmark in sorted({r['benchmark'] for r in results}):
        runs = {r['scrubber']: r for r in results if r['benchmark'] == benchmark and r['scrubber'] in systems}
        policies = set()
        docs = {}
        for system, run in runs.items():
            header = run['header']
            if header.get('mode') != 'replacement' or header.get('limit') is not None:
                raise ValueError('Shared comparisons require complete replacement evaluations')
            policies.add(json.dumps({k: header.get(k) for k in
                                    ('version', 'code_sha256', 'tokenizer', 'supported_types_only')}, sort_keys=True))
            with gzip.open(run['records_path'], 'rt') as stream:
                docs[system] = {(d['id'], d['fingerprint'], d['occurrence']): d
                                for line in stream if (d := json.loads(line))['track'] == 'verified'}
        if len(policies) > 1:
            raise ValueError('Incompatible evaluation policies')
        shared = set.intersection(*(set(d) for d in docs.values())) if docs else set()
        for system in systems:
            run = runs.get(system)
            if run is None:
                diagnostics.append(dict(benchmark=benchmark, scrubber=system, status='missing'))
                continue
            all_counts = Counter()
            for counts in run['counts'].values():
                all_counts.update(counts)
            gold = all_counts['char_tp'] + all_counts['char_fn']
            verified = run['counts']['verified']
            known_gold = verified.get('char_tp', 0) + verified.get('char_fn', 0)
            unavailable = run['records'].get('unavailable', 0)
            diagnostics.append(dict(benchmark=benchmark, scrubber=system, status='complete',
                participants=','.join(sorted(runs)), shared_documents=len(shared),
                excluded=sum(run['records'].values()) - len(shared),
                kinds=run['header']['kinds'], scoring_policy=run['header'].get('scoring_policy'),
                full_char_recall_lower=verified.get('char_tp', 0) / gold if gold and not unavailable else math.nan,
                full_char_recall_upper=(verified.get('char_tp', 0) + gold - known_gold) / gold if gold and not unavailable else math.nan))
            rows.append(dict(benchmark=benchmark, scrubber=system, shared_documents=len(shared),
                kinds=run['header']['kinds'], scoring_policy=run['header'].get('scoring_policy'),
                incomplete_gold=benchmark in SINGLE_PERSON_BENCHMARKS,
                **aggregate(docs[system][key]['counts'] for key in sorted(shared))))
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


METRICS = ('char_precision', 'char_recall', 'char_f1', 'token_f1', 'span_f1')


LEVEL_METRICS = ('precision', 'recall', 'f1')
METRIC_NAMES = {'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1'}
LEVEL_NAMES = {'char': 'Character', 'token': 'Token', 'span': 'Exact span'}
LEVEL_CAPTIONS = {
    'char': 'Characters inside changed source intervals carry the credit, so partial coverage of an annotation scores partially.',
    'token': 'Source word tokens overlapping a changed interval carry the credit; partial coverage of an annotation scores partially.',
    'span': 'Exact spans require identical boundaries after merging overlapping or adjacent intervals, so partial coverage earns nothing here.',
}
AVERAGING_CAPTIONS = {
    'micro': 'Micro scores pool counts over documents with surviving in-scope gold.',
    'macro': ('Macro scores average documents with surviving in-scope gold, '
              'using zero precision when a scored document has no predictions.'),
}


def level_table(frame, systems, *, level, averaging):
    """Precision, recall and F1 per benchmark at one scoring level and one averaging convention."""
    from ..common.latex import latex_table, grey, bold
    entity = 'scoring_policy' in frame and frame.scoring_policy.eq('entity_replacement_v1').all()
    if 'scoring_policy' in frame and frame.scoring_policy.dropna().nunique() > 1:
        raise ValueError('Mixed table scoring policies')
    level_name = ({'span': 'Entity replacement', 'token': 'Token-weighted entity replacement',
                   'char': 'Character-weighted entity replacement'}[level] if entity else LEVEL_NAMES[level])
    policy_caption = ('Each substantively replaced entity receives its full source weight. Case and formatting changes receive no credit. '
        'Weights are per annotation; overlapping annotations are not merged. Extra changed clean words are false positives '
        '(contiguous word runs at entity level). ICU scoring counts words/numbers, excluding standalone punctuation; '
        'character weights count letters, marks and numbers.' if entity else LEVEL_CAPTIONS[level])
    rows, keys = [], []
    for benchmark in sorted(frame.benchmark.unique()):
        subset = frame[frame.benchmark.eq(benchmark)].set_index('scrubber')
        for metric in LEVEL_METRICS:
            column = f'{level}_{metric}_{averaging}'
            values = [subset.at[system, column] if system in subset.index else math.nan for system in systems]
            displayed = [None if pd.isna(v) else f'{v:.3f}' for v in values]
            ranked = sorted({v for v in displayed if v is not None}, key=float, reverse=True)
            cells = []
            for value in displayed:
                cell = '--' if value is None else (bold(value) if value == ranked[0] else
                       rf'\underline{{{value}}}' if len(ranked) > 1 and value == ranked[1] else value)
                if value is not None and benchmark in SINGLE_PERSON_BENCHMARKS and metric != 'recall':
                    cell = grey(cell)
                cells.append(cell)
            rows.append(cells)
            keys.append((benchmark, METRIC_NAMES[metric]))
    cells = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(keys, names=['Benchmark', 'Metric']), columns=systems)
    return '% Requires xcolor\n' + latex_table(cells, escape_cells=False,
        caption=(f'{level_name} {averaging} scores on the full input population, with confirmed changed source '
                 'operations where reconstructable and output-diff estimates otherwise. Estimated boundaries are approximate. '
                 'Each row uses its recorded category scope; per-scrubber scopes may have different denominators. '
                 'Documents without surviving in-scope gold are excluded from all scores. '
                 f'{policy_caption} {AVERAGING_CAPTIONS[averaging]} '
                 'Grey SPY and Privasis precision/F1 are incomplete-gold estimates. '
                 'Best displayed scores are bold; second distinct scores are underlined, including ties.'),
        label=f'tab:benchmark-replacements-{level}-{averaging}')


def level_tables(frame, systems):
    """One table per scoring level and averaging convention, keyed by `(level, averaging)`."""
    return {(level, averaging): level_table(frame, systems, level=level, averaging=averaging)
            for level in s.LEVELS for averaging in ('micro', 'macro')}


def common_categories(systems):
    """Resolve one vocabulary for all benchmarks from the selected systems."""
    from .kind_scope import claimed_scope
    from .labels import PII_KINDS
    if not systems:
        raise ValueError('Select at least one system')
    return frozenset.intersection(*(claimed_scope(system, PII_KINDS) for system in systems))


def _document_key(doc):
    return (doc['id'], doc['fingerprint'], doc['occurrence'])


def _read_documents(run, counts_key='counts'):
    """The cached per-document rows of one run keyed by (id, fingerprint, occurrence)."""
    masking = run['header'].get('scoring_policy') == 'mask_coverage_v1'
    docs = {}
    with gzip.open(run['records_path'], 'rt') as stream:
        for line in stream:
            doc = json.loads(line)
            key = _document_key(doc)
            if key in docs or doc['track'] not in (('verified', 'estimated', 'unavailable') if masking else ('verified', 'estimated')):
                raise ValueError('Duplicate or unavailable records')
            if not isinstance(doc.get(counts_key), dict):
                raise ValueError(f'Missing {counts_key}; re-evaluate outputs')
            docs[key] = doc
    if len(docs) != sum(run['records'].values()):
        raise ValueError('Incomplete record cache')
    return docs


def verified_population(results, systems=None, *, include_estimated=False):
    """Per benchmark, the documents every system's run verified: the population `full_population` can score on.

    Mask-coverage evidence is per system (a masker's placeholder replay can be ambiguous where PII-RADAR's gate is
    always readable), so each system's own verified set is a different, non-random slice of the benchmark.
    Set include_estimated=True to include usable alignment estimates, without relabeling their evidence.
    Intersecting them scores every system on the same documents. Every system must have a run per benchmark.
    """
    systems = sorted(set(systems or [r['scrubber'] for r in results]))
    population = {}
    for benchmark in sorted({r['benchmark'] for r in results}):
        runs = [r for r in results if r['benchmark'] == benchmark and r['scrubber'] in systems]
        if sorted(r['scrubber'] for r in runs) != systems:
            raise ValueError(f'Every system needs a run on {benchmark} to share a population: '
                             f'{sorted(set(systems) - {r["scrubber"] for r in runs})} missing')
        if any(r['header'].get('scoring_policy') != 'mask_coverage_v1' for r in runs):
            raise ValueError('Shared populations are defined for mask coverage runs')
        shared = None
        for run in runs:
            verified = frozenset(key for key, doc in _read_documents(run).items() if doc['track'] in (('verified', 'estimated') if include_estimated else ('verified',)))
            shared = verified if shared is None else shared & verified
        population[benchmark] = shared
    return population


def full_population(results, systems=None, *, counts_key='counts', scope_policy='common', population=None, include_estimated=False):
    """Score every input; missing runs are diagnostics, invalid runs are errors.

    Under mask coverage a score row counts verified documents (plus estimates when include_estimated=True),
    gold included, so rows sum into pooled
    rates; the coverage frame keeps the totals over all input documents. With `population` (per benchmark, the
    document keys of `verified_population`) a row scores those documents only, so every system is read on the
    same texts; a population document a run did not verify is an error, and `documents` still counts every input.
    """
    from .kind_scope import claimed_scope
    from .labels import PII_KINDS
    if scope_policy not in ('common', 'per_scrubber'):
        raise ValueError('Unknown scope policy')
    systems = sorted(set(systems or [r['scrubber'] for r in results]))
    rows, diagnostics = [], []
    for benchmark in sorted({r['benchmark'] for r in results}):
        runs = [r for r in results if r['benchmark'] == benchmark and r['scrubber'] in systems]
        if len({r['scrubber'] for r in runs}) != len(runs):
            raise ValueError('Duplicate runs')
        if population is not None and benchmark not in population:
            raise ValueError(f'No shared population for {benchmark}')
        scored_keys = None if population is None else frozenset(population[benchmark])
        policies, inputs, denominators = set(), None, None
        for run in runs:
            header, system = run['header'], run['scrubber']
            masking = header.get('scoring_policy') == 'mask_coverage_v1'
            if header.get('mode') != ('selection' if masking else 'replacement') or header.get('limit') is not None:
                raise ValueError('Full comparisons require complete replacement evaluations')
            if run['records'].get('unavailable', 0) and not masking:
                raise ValueError(f'Unavailable records: {benchmark}/{system}')
            policy_keys = (
                'version', 'code_sha256', 'tokenizer', 'kinds', 'scope_systems',
                'explicit_scope', 'scoring_policy', 'supported_types_only')
            if scope_policy == 'per_scrubber':
                if (not header.get('supported_types_only') or
                        set(header.get('kinds') or ()) != set(claimed_scope(system, PII_KINDS))):
                    raise ValueError(f'Invalid supported category scope: {system}')
                policy_keys = tuple(k for k in policy_keys if k != 'kinds')
            policies.add(json.dumps({k: header.get(k) for k in policy_keys}, sort_keys=True))
            if len(policies) > 1:
                raise ValueError('Incompatible evaluation policies or category scopes')
            docs = _read_documents(run, counts_key)
            if inputs is not None and set(docs) != inputs:
                raise ValueError(f'Mismatched input populations: {benchmark}/{system}')
            inputs = set(docs)
            if scored_keys is not None:
                if not masking:
                    raise ValueError('Shared populations are defined for mask coverage runs')
                if not scored_keys <= inputs:
                    raise ValueError(f'Shared population is not a subset of the inputs: {benchmark}/{system}')
                if any(docs[key]['track'] not in (('verified', 'estimated') if include_estimated else ('verified',)) for key in scored_keys):
                    raise ValueError(f'Shared population holds unverified documents: {benchmark}/{system}')
            def scored(doc):
                return doc['track'] in (('verified', 'estimated') if masking and include_estimated else ('verified',)) and (scored_keys is None or _document_key(doc) in scored_keys)
            gold = {key: tuple((doc[counts_key][f'gold_{level}'] if masking else doc[counts_key].get(f'{level}_tp', 0) + doc[counts_key].get(f'{level}_fn', 0))
                              for level in s.LEVELS) for key, doc in docs.items()}
            if scope_policy == 'common' and counts_key != 'supported_counts' and denominators is not None and gold != denominators:
                raise ValueError('Mismatched common-scope gold denominators')
            denominators = gold
            metadata = dict(benchmark=benchmark, scrubber=system, documents=len(docs),
                            systems=','.join(systems), kinds=header.get('kinds'),
                            scope_policy=scope_policy, scoring_policy=header.get('scoring_policy'),
                            incomplete_gold=benchmark in SINGLE_PERSON_BENCHMARKS,
                            population='shared' if scored_keys is not None else 'own',
                            include_estimated=include_estimated)
            if counts_key == 'supported_counts':
                metadata['kinds'] = sorted(claimed_scope(system, PII_KINDS))
            if masking:
                from .mask_coverage import aggregate as mask_aggregate
                scores = mask_aggregate(d[counts_key] for d in docs.values() if scored(d))
            else:
                scores = aggregate(d[counts_key] for d in docs.values())
            coverage = dict(**metadata, status='complete', scored_documents=scores['scored_documents'],
                            excluded_no_gold_documents=scores['excluded_no_gold_documents'])
            if masking:
                coverage.update({key: scores[key] for key in ('scored_gold_documents', 'no_gold_documents')})
            for level in s.LEVELS:
                coverage[f'gold_{level}'] = sum(v[s.LEVELS.index(level)] for v in gold.values())
                if masking:
                    # Mask-coverage rates read the verified documents only, so a row's gold is theirs too and
                    # summed rows pool into the same rates. The total, which also counts the gold of documents
                    # without usable evidence, stays a coverage figure.
                    scores.setdefault(f'gold_{level}', 0)
                else:
                    scores[f'gold_{level}'] = coverage[f'gold_{level}']
            tracks = ('verified', 'estimated', 'unavailable') if masking else ('verified', 'estimated')
            subsets = {track: [d for d in docs.values() if d['track'] == track] for track in tracks}
            if scored_keys is not None:
                # The scored slice, and the verified documents another system's evidence kept out of it.
                subsets['population'] = [d for d in docs.values() if scored(d)]
                subsets['unshared_verified'] = [d for d in subsets['verified'] if not scored(d)]
            for track, subset in subsets.items():
                coverage[f'{track}_documents'] = len(subset)
                coverage[f'{track}_document_share'] = len(subset) / len(docs) if docs else math.nan
                for level in s.LEVELS:
                    support = sum((d[counts_key][f'gold_{level}'] if masking else d[counts_key].get(f'{level}_tp', 0) + d[counts_key].get(f'{level}_fn', 0)) for d in subset)
                    coverage[f'{track}_gold_{level}'] = support
                    total = coverage[f'gold_{level}']
                    coverage[f'{track}_gold_{level}_share'] = support / total if total else math.nan
            if masking:
                scores.update({k: v for k, v in coverage.items() if k not in metadata and k not in scores})
            rows.append(dict(**metadata, **scores))
            diagnostics.append(coverage)
        for system in sorted(set(systems) - {r['scrubber'] for r in runs}):
            diagnostics.append(dict(benchmark=benchmark, scrubber=system, status='missing', systems=','.join(systems)))
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def sensitivity_frame(main, uniform):
    """Uniform minus main scores and dense ranks, tied at table precision."""
    keys = ['benchmark', 'scrubber']
    merged = main.merge(uniform, on=keys, suffixes=('_main', '_uniform'), validate='one_to_one')
    if len(merged) != len(main) or len(merged) != len(uniform):
        raise ValueError('Sensitivity populations differ')
    rows = []
    for metric in METRICS:
        for averaging in ('micro', 'macro'):
            column = f'{metric}_{averaging}'
            part = merged[keys].copy()
            for method in ('main', 'uniform'):
                part[method] = merged[f'{column}_{method}']
                displayed = part[method].map(lambda v: float(f'{v:.3f}'))
                part[f'{method}_rank'] = displayed.groupby(part.benchmark).rank(method='dense', ascending=False)
            part['difference'] = part.uniform - part.main
            part['rank_change'] = part.uniform_rank - part.main_rank
            part['ranking_changed'] = part.rank_change.ne(0) & part.rank_change.notna()
            rows.append(part.assign(metric=metric, averaging=averaging))
    return pd.concat(rows, ignore_index=True)
