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
    from src.edit_regen.iclr_eval.benchmarks import selection, mask_coverage, mask_coverage_sweep
    from src.edit_regen.iclr_eval.benchmarks.registry import SINGLE_PERSON_BENCHMARKS
    if not 0 <= threshold <= 1:
        raise ValueError('Copy threshold must be in [0, 1]')
    counts, coverage = defaultdict(list), {}
    populations = defaultdict(Counter)
    for row in rows:
        require(row, ['benchmark', 'scrubber', 'text', 'spans'])
        key = row['benchmark'], row['scrubber']
        # pii_masker full_population writes every evidence count, 0 included; a missing Counter key became NaN.
        record = coverage.setdefault(key, Counter(dict.fromkeys(
            ('documents', 'input_gold_token', 'input_gold_span', 'unavailable_documents',
             'verified_documents', 'estimated_documents'), 0)))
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
                           **mask_coverage.aggregate(counts[(benchmark, system)]),
                           incomplete_gold=benchmark in SINGLE_PERSON_BENCHMARKS))
    # The complete-gold micro average (the masking tables' `Micro avg` column) as benchmark `complete_gold`.
    return {'metrics': pd.DataFrame(output + mask_coverage_sweep.pooled_rows(pd.DataFrame(output)))}


def shape(rows, *, kind_scope='claimed'):
    from src.edit_regen.iclr_eval.benchmarks import structural_checks as sc, surrogate_outcomes as so
    from src.edit_regen.iclr_eval.benchmarks import regen_conditioning as rc, value_ranks
    graded, conditioning, matches = [], [], []
    for row in rows:
        # Rows with the reserved scrubber `gold` are the benchmarks' own gold values (pii_masker's
        # `replaced_spans.gold_frame`: every gold span of the documents, its value in `value`); they give the
        # Ground Truth reference row and are graded by the same rules.
        gold = row.get('scrubber') == so.GOLD
        field = 'value' if gold else 'surrogate'
        require(row, ['scrubber', 'label', field])
        system, label, value = row['scrubber'], row['label'], row[field]
        # Ground Truth keeps the shared scope under every setting (pii_masker notebooks/benchmark_shape_eval.ipynb
        # cells 2 and 4: the gold frame is restricted to `KINDS`, not to a system's claimed kinds).
        allowed = scope(system, 'all' if kind_scope == 'all' else 'pii') if gold else scope(system, kind_scope)
        if allowed is not None and label not in allowed:
            continue
        if not isinstance(value, str):
            raise ValueError(f'{field} must be a string')
        # Conditioning includes non-verifiable kinds, as in the notebook.
        # pii_masker regen_conditioning.conditioning_frame keeps every span whose document has a profile row, even
        # one whose profiles parse to nothing (all `unrelated`, `no_field`); only a missing `profiles` skips the span.
        if not gold and row.get('profiles') is not None and label in rc.PROFILE_KINDS:
            match = rc.match_profile(value, label, row['profiles'], language=row.get('language'))
            conditioning.append(dict(scrubber=system, label=label, **asdict(match),
                                     merged_category=rc.merge_category(match.category)))
            # pii_masker regen_conditioning._match_batch: the own-profile category and whether the document's
            # profiles state none of the kind's fields.
            matches.append({'scrubber': system, 'label': label, rc.OWN: match.category,
                            rc.NO_FIELD: not rc.EXPECTED_SEPARATOR.join(rc.profile_values(label, row['profiles']))})
        if label not in sc.VERIFIABLE_KINDS:
            continue
        # The gold frame has no identity column (pii_masker surrogate_outcomes.classify reads it as empty).
        identity = () if gold else row.get('identity') or ()
        if isinstance(identity, str):
            identity = identity.split('|')
        countries = sc.countries_for(label, identity=identity, region=row.get('region'),
                                    locale=row.get('locale'), language=row.get('language'))
        category, reason = so.categorize(value, label, countries=countries, language=row.get('language'))
        graded.append(dict(scrubber=system, label=label, surrogate=value, category=category, reason=reason,
                           benchmark=row.get('benchmark')))
    details = pd.DataFrame(graded, columns=['scrubber', 'label', 'surrogate', 'category', 'reason', 'benchmark'])
    outcomes = details.groupby(['scrubber', 'label', 'category'], sort=True).size().rename('count').reset_index()
    if len(outcomes):
        outcomes['share'] = outcomes['count'] / outcomes.groupby(['scrubber', 'label'])['count'].transform('sum')
    ranks = []
    for (system, label), group in details.groupby(['scrubber', 'label']):
        ranks.extend(dict(scrubber=system, label=label, **r) for r in value_ranks.rank_rows(Counter(group.surrogate)))
    # pii_masker value_ranks.all_kinds_rank_frame / gold_all_kinds_rank_frame: one pooled `all` cell per system, every
    # kind's values in one counter. Insertion order (which decides ties) as there: a system's per-kind counters in
    # turn; the gold values benchmark by benchmark, each benchmark's kinds in turn.
    for system, group in details.groupby('scrubber'):
        pooled_values = Counter()
        by_benchmark = (group.groupby('benchmark', sort=False, dropna=False) if system == so.GOLD
                        else [(None, group)])
        for _, part in by_benchmark:
            for _, cell in part.groupby('label', sort=False):
                pooled_values.update(Counter(cell.surrogate))
        ranks.extend(dict(scrubber=system, label=so.ALL_KINDS, **r) for r in value_ranks.rank_rows(pooled_values))
    # pii_masker surrogate_outcomes.build: one pooled row per system over the verifiable kinds, Ground Truth last,
    # and the kind x system valid share (cells under MIN_CELL_SPANS spans NaN). Systems keep their input order.
    order = list(dict.fromkeys(details.scrubber))
    if len(details):
        frame = so.outcome_frame(details)
        pooled = so.ordered(so.share_table(frame), order).rename_axis(so.SCRUBBER).reset_index()
        by_kind = so.ordered(so.valid_pivot(frame, kinds=sc.VERIFIABLE_KINDS), order, axis=1)
        by_kind = by_kind.rename_axis(so.LABEL).reset_index()
    else:
        pooled = pd.DataFrame(columns=[so.SCRUBBER, *so.CATEGORIES, so.SPANS])
        by_kind = pd.DataFrame(columns=[so.LABEL])
    # pii_masker regen_conditioning.build(..., merge_near_copies=True), as notebooks/benchmark_shape_eval.ipynb
    # cell 8 calls it: per scrubber, over PROFILE_KINDS inside its kind scope.
    own, summary = {}, {}
    matched = pd.DataFrame(matches, columns=['scrubber', 'label', rc.OWN, rc.NO_FIELD])
    for system, group in matched.groupby('scrubber', sort=False):
        allowed = scope(system, kind_scope)
        kinds = tuple(k for k in rc.PROFILE_KINDS if allowed is None or k in allowed)
        reported = rc.merge_near_copy_labels(group)
        own[system] = rc.share_table(reported, reading=rc.OWN, kinds=kinds, categories=rc.MERGED_CATEGORIES)
        summary[system] = rc.summary_table(reported, kinds=kinds, categories=rc.MERGED_CATEGORIES)
    summary_columns = [f'{rc.FROM_PROFILE_SHARE}_{rc.OWN}', rc.EXACT, rc.NO_FIELD, rc.SPANS]
    conditioning_own = (pd.concat(own, names=['scrubber']).reset_index() if own else
                        pd.DataFrame(columns=['scrubber', 'label', *rc.MERGED_CATEGORIES, rc.SPANS]))
    conditioning_summary = (pd.concat(summary, names=['scrubber']).reset_index() if summary else
                            pd.DataFrame(columns=['scrubber', 'label', *summary_columns]))
    return {'outcomes': outcomes, 'details': details, 'value_ranks': pd.DataFrame(ranks),
            'conditioning': pd.DataFrame(conditioning, columns=['scrubber', 'label', 'category', 'own_distance',
                'other_distance', 'other_kind', 'other_value', 'merged_category']),
            'pooled': pooled, 'by_kind': by_kind,
            'conditioning_own': conditioning_own, 'conditioning_summary': conditioning_summary}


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
            from src.edit_regen.iclr_eval.benchmarks.mask_coverage_sweep import blank_incomplete_gold
            # As the original sweep tables: precision and F1 of incomplete-gold benchmarks are blank.
            frames['sweep'] = blank_incomplete_gold(pd.concat(
                [masking(rows, kind_scope=args.kind_scope, threshold=t)['metrics'] for t in grid], ignore_index=True))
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
