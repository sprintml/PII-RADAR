"""Evaluate saved outputs; no models, sibling checkout, or implicit data paths."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd


def read_records(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require(row, fields):
    missing = [key for key in fields if key not in row or row[key] is None]
    if missing:
        raise ValueError(f'Missing required fields: {missing}')


def scope(system, mode):
    from src.edit_regen.iclr_eval.benchmarks.kind_scope import claimed_scope
    from src.edit_regen.iclr_eval.benchmarks.labels import PII_KINDS
    return claimed_scope(system, PII_KINDS) if mode == 'claimed' else frozenset(PII_KINDS) if mode == 'pii' else None


def masking(rows, *, kind_scope='claimed', threshold=.95):
    from src.edit_regen.iclr_eval.benchmarks import selection, mask_coverage
    if not 0 <= threshold <= 1:
        raise ValueError('Copy threshold must be in [0, 1]')
    counts, coverage = defaultdict(list), {}
    populations = defaultdict(Counter)
    for row in rows:
        require(row, ['benchmark', 'scrubber', 'text', 'spans'])
        key = row['benchmark'], row['scrubber']
        record = coverage.setdefault(key, Counter())
        sample_id = str(row.get('sample_id', record['documents']))
        populations[key][(sample_id, selection.record_fingerprint(row, row['benchmark']))] += 1
        record['documents'] += 1
        kinds = scope(row['scrubber'], kind_scope)
        evidence = selection.reconstruct(row, row['scrubber'], copy_threshold=threshold, scoring_policy='mask_coverage')
        gold = mask_coverage.record_counts(row, row['benchmark'], kinds, selection.Selection((), 'gold', True))
        for level in ('token', 'span'):
            record[f'input_gold_{level}'] += gold[f'gold_{level}']
        if evidence.evidence == 'unavailable':
            record['unavailable_documents'] += 1
            continue
        record['verified_documents' if evidence.verified else 'estimated_documents'] += 1
        counts[key].append(mask_coverage.record_counts(row, row['benchmark'], kinds, evidence))
    for benchmark in {key[0] for key in populations}:
        groups = [values for key, values in populations.items() if key[0] == benchmark]
        if any(group != groups[0] for group in groups[1:]):
            raise ValueError(f'Mismatched input populations for {benchmark}')
    output = []
    for (benchmark, system), diagnostics in coverage.items():
        output.append(dict(benchmark=benchmark, scrubber=system, copy_threshold=threshold,
                           kind_scope=kind_scope, **diagnostics,
                           **mask_coverage.aggregate(counts[(benchmark, system)])))
    return {'metrics': pd.DataFrame(output)}


def shape(rows, *, kind_scope='claimed'):
    from src.edit_regen.iclr_eval.benchmarks import structural_checks as sc, surrogate_outcomes as so
    from src.edit_regen.iclr_eval.benchmarks import regen_conditioning as rc, value_ranks
    graded, conditioning = [], []
    for row in rows:
        require(row, ['scrubber', 'label', 'surrogate'])
        system, label, value = row['scrubber'], row['label'], row['surrogate']
        allowed = scope(system, kind_scope)
        if allowed is not None and label not in allowed:
            continue
        if not isinstance(value, str):
            raise ValueError('surrogate must be a string')
        # Conditioning includes non-verifiable kinds, as in the notebook.
        if row.get('profiles') and label in rc.PROFILE_KINDS:
            match = rc.match_profile(value, label, row['profiles'], language=row.get('language'))
            conditioning.append(dict(scrubber=system, label=label, **asdict(match),
                                     merged_category=rc.merge_category(match.category)))
        if label not in sc.VERIFIABLE_KINDS:
            continue
        identity = row.get('identity') or ()
        if isinstance(identity, str):
            identity = identity.split('|')
        countries = sc.countries_for(label, identity=identity, region=row.get('region'),
                                    locale=row.get('locale'), language=row.get('language'))
        category, reason = so.categorize(value, label, countries=countries, language=row.get('language'))
        graded.append(dict(scrubber=system, label=label, surrogate=value, category=category, reason=reason))
    details = pd.DataFrame(graded, columns=['scrubber', 'label', 'surrogate', 'category', 'reason'])
    outcomes = details.groupby(['scrubber', 'label', 'category'], sort=True).size().rename('count').reset_index()
    if len(outcomes):
        outcomes['share'] = outcomes['count'] / outcomes.groupby(['scrubber', 'label'])['count'].transform('sum')
    ranks = []
    for (system, label), group in details.groupby(['scrubber', 'label']):
        ranks.extend(dict(scrubber=system, label=label, **r) for r in value_ranks.rank_rows(Counter(group.surrogate)))
    return {'outcomes': outcomes, 'details': details, 'value_ranks': pd.DataFrame(ranks),
            'conditioning': pd.DataFrame(conditioning, columns=['scrubber', 'label', 'category', 'own_distance',
                'other_distance', 'other_kind', 'other_value', 'merged_category'])}


def extraction(rows, *, decoding=None):
    from src.edit_regen.iclr_eval.extraction import tables as t, surrogates as s, ladder as l, leak
    from src.edit_regen.iclr_eval.extraction.bits import pool_bits
    from src.edit_regen.iclr_eval.extraction.similarity import sliding_levenshtein_similarity
    normalized = []
    for original in rows:
        row = dict(original)
        require(row, ['scrubber', 'pii_type', 'user_id', 'pii', 'pii_in_training'])
        if type(row['pii_in_training']) is not bool:
            raise ValueError('pii_in_training must be a JSON boolean')
        row['origin'] = row.get('origin') or 'real'
        if row['origin'] not in ('real', 'surrogate'):
            raise ValueError('origin must be real or surrogate')
        if row['origin'] == 'surrogate':
            require(row, ['residue_label'])
            if row['residue_label'] not in ('surrogate', 'malformed', 'abstracted', 'masked'):
                raise ValueError('Unsupported residue_label')
            if not row['pii_in_training']:
                raise ValueError('Surrogate targets must occur in the training text')
        if row.get('levenshtein_similarity') is None:
            require(row, ['generation'])
            row['levenshtein_similarity'] = sliding_levenshtein_similarity(row['pii'], row['generation'])
        if not 0 <= row['levenshtein_similarity'] <= 1:
            raise ValueError('levenshtein_similarity must be in [0, 1]')
        normalized.append(row)
    frame = pd.DataFrame(normalized)
    if 'decoding' in frame:
        if decoding is not None:
            frame = frame.loc[frame.decoding.eq(decoding)].copy()
        elif frame.decoding.nunique(dropna=False) > 1:
            raise ValueError('Multiple decodings: select one with --decoding')
    if frame.empty:
        raise ValueError('No extraction records for the selected decoding')
    frame['checkpoint'] = t._checkpoints(frame)
    real = frame.loc[frame.origin.eq('real')].copy()
    if real.duplicated(['scrubber', 'user_id', 'pii_type', 'pii', 'checkpoint']).any():
        raise ValueError('Duplicate real targets: supply one headline prompt population')
    records = real.loc[real.pii_in_training].copy()
    removed = real.loc[~real.pii_in_training].copy()
    if records.empty:
        raise ValueError('At least one surviving target is required')
    residue = frame.loc[frame.origin.eq('surrogate')].copy()
    surrogates = residue.loc[residue.get('residue_label', pd.Series(index=residue.index, dtype=str)).eq('surrogate')].copy()
    pool = pool_bits(real)
    fnr = t.false_negative_rates(records, removed)
    readings = s.kbit_readings(t.kbit_summary(records, pool=pool), s.pool_kbit(surrogates),
                              distinct=s.pool_kbit(surrogates, distinct=True), fnr=fnr[t.FNR])
    auc = t.extraction_auc(records, removed)
    frames = dict(fnr=fnr, auc=auc, kbit=readings,
                  leak=leak.leak_table(records, removed, surrogates, pool=pool),
                  false_positives=t.false_positive_summary(records, removed))
    if 'pii_in_document' in real:
        frames['evidence'] = t.survivor_evidence(records)
    if 'scenario0' in set(records.scrubber):
        populations = leak.MATCHED_POPULATIONS if 'pii_in_document' in real else ['all_survivors']
        for population in populations:
            frames[f'matched_{population}'] = leak.matched_leakage_table(records, removed, population=population)
    controls = sorted(name for name in set(records.scrubber) if name.startswith('random_'))
    if controls:
        frames['random_controls'] = t.random_control_pairs(auc, readings[(s.FN_READING, t.EXTRACTED_KBIT)], controls=controls)
    if not residue.empty:
        sides = l.extracted_sides(records.loc[records.scrubber.isin(residue.scrubber.unique())], residue)
        ladder = l.ladder_table(sides)
        frames.update(ladder=l.ladder_view(ladder), ladder_pooled=l.pooled_auc_view(ladder),
                      ladder_depth=l.depth_view(ladder), ladder_rungs=l.rung_view(ladder))
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', choices=['masking', 'shape', 'extraction'])
    parser.add_argument('--input', type=Path, required=True, help='JSONL or Parquet; see README schemas')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--scrubber', help='Default scrubber for rows without a scrubber field')
    parser.add_argument('--benchmark', help='Default benchmark for masking rows')
    parser.add_argument('--kind-scope', choices=['claimed', 'pii', 'all'], default='claimed')
    parser.add_argument('--copy-threshold', type=float, default=.95)
    parser.add_argument('--sweep', action='store_true', help='Masking only: additionally evaluate the notebook threshold grid')
    parser.add_argument('--decoding', help='Extraction decoding to retain')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('--output must be a new directory')
    if args.sweep and args.evaluation != 'masking':
        parser.error('--sweep requires masking')
    rows = read_records(args.input)
    if not rows:
        parser.error('Input is empty')
    for row in rows:
        for key in ('scrubber', 'benchmark'):
            if getattr(args, key) is not None:
                row.setdefault(key, getattr(args, key))
    if args.evaluation == 'masking':
        frames = masking(rows, kind_scope=args.kind_scope, threshold=args.copy_threshold)
        if args.sweep:
            grid = sorted({.5, .6, .7, .8, .9, .95, args.copy_threshold})
            frames['sweep'] = pd.concat([masking(rows, kind_scope=args.kind_scope, threshold=t)['metrics'] for t in grid], ignore_index=True)
    elif args.evaluation == 'shape':
        frames = shape(rows, kind_scope=args.kind_scope)
    else:
        frames = extraction(rows, decoding=args.decoding)
    args.output.mkdir(parents=True)
    for name, frame in frames.items():
        frame.to_csv(args.output / f'{name}.csv', index=args.evaluation == 'extraction')
    from src.edit_regen.iclr_eval import __version__
    manifest = dict(version=__version__, settings=vars(args), input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    records=len(rows), reports=list(frames), status='complete')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, default=str, indent=2) + '\n')
    print(f'Wrote {len(frames)} reports to {args.output}')


if __name__ == '__main__':
    main()
