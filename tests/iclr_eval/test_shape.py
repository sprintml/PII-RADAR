"""Whether surrogates are well-formed and where they came from (`cli.shape`, `structural_checks`, `regen_conditioning`)."""

import pytest

from tests.iclr_eval import builders  # noqa: F401  (skips this module without the iclr-eval extra)
from src.edit_regen.iclr_eval.benchmarks import regen_conditioning as rc
from src.edit_regen.iclr_eval.benchmarks import structural_checks as sc
from src.edit_regen.iclr_eval.cli import shape


def test_shape_and_conditioning():
    rows = [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org',
                 profiles=[{'email': 'anna@northwind.org'}]),
            dict(scrubber='regen_final', label='EMAIL', surrogate='[EMAIL]'),
            dict(scrubber='regen_final', label='IPV4', surrogate='999.1.1.1')]
    result = shape(rows)
    assert list(result['details'].category) == ['valid', 'placeholder', 'invalid']
    assert len(result['conditioning']) == 1
    assert result['conditioning'].iloc[0].own_distance == 0
    assert result['value_ranks'].groupby(['scrubber', 'label'])['share'].sum().eq(1).all()


def test_shape_pooled_ground_truth_and_conditioning_summary():
    profile = {'email': 'anna@northwind.org', 'given_name': 'Anna', 'last_name': 'Berg', 'city': 'Springfield'}
    replaced = [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org', profiles=[profile]),
                dict(scrubber='regen_final', label='EMAIL', surrogate='[EMAIL]'),
                dict(scrubber='regen_final', label='IPV4', surrogate='999.1.1.1'),
                # Not verifiable: conditioning only. Exact (derived full name), near copy, no postcode field.
                dict(scrubber='regen_final', label='PERSON_NAME', surrogate='Anna Berg', profiles=[profile]),
                dict(scrubber='regen_final', label='CITY', surrogate='Springfeld', profiles=[profile]),
                dict(scrubber='regen_final', label='ZIPCODE', surrogate='90210', profiles=[profile])]
    # Ground Truth rows: reserved scrubber `gold`, the gold value in `value`, no surrogate.
    gold = [dict(scrubber='gold', label='EMAIL', value='ben@northwind.org'),
            dict(scrubber='gold', label='EMAIL', value='carl@northwind.org'),
            dict(scrubber='gold', label='PERSON_NAME', value='Ben Carter')]
    result = shape(gold + replaced)

    pooled = result['pooled'].set_index('scrubber')
    assert list(pooled.index) == ['regen_final', 'gold']  # Ground Truth last, whatever the input order
    assert list(pooled.columns) == ['placeholder', 'invalid', 'valid', 'n']
    assert pooled.loc['regen_final', ['placeholder', 'invalid', 'valid']].tolist() == pytest.approx([1 / 3] * 3)
    assert pooled.loc['regen_final', 'n'] == 3
    assert pooled.loc['gold', 'valid'] == 1 and pooled.loc['gold', 'n'] == 2
    by_kind = result['by_kind'].set_index('label')
    assert list(by_kind.index) == ['EMAIL', 'IPV4', 'all']
    assert list(by_kind.columns) == ['regen_final', 'gold']
    assert by_kind.isna().all().all()  # every cell is under MIN_CELL_SPANS replaced spans
    assert 'gold' not in set(result['conditioning'].scrubber)
    assert 'gold' not in set(shape(replaced)['pooled'].scrubber)

    spans = result['conditioning'].set_index('label')
    assert spans.loc['CITY', 'category'] == 'near_copy' and spans.loc['CITY', 'merged_category'] == 'reformatted'
    own = result['conditioning_own'].set_index(['scrubber', 'label'])
    assert list(own.columns) == ['exact', 'reformatted', 'other_field', 'unrelated', 'n']
    assert list(own.loc['regen_final'].index) == ['PERSON_NAME', 'EMAIL', 'CITY', 'ZIPCODE', 'all']
    assert own.loc[('regen_final', 'all'), ['exact', 'reformatted', 'other_field', 'unrelated']].tolist() == \
        pytest.approx([.5, .25, 0, .25])
    summary = result['conditioning_summary'].set_index(['scrubber', 'label'])
    assert list(summary.columns) == ['from_profile_own', 'exact', 'no_field', 'n']
    assert summary.loc[('regen_final', 'all')].tolist() == pytest.approx([.75, .5, .25, 4])
    assert summary.loc[('regen_final', 'ZIPCODE'), 'no_field'] == 1
    assert summary.loc[('regen_final', 'CITY'), 'from_profile_own'] == 1


def test_private_ip_is_a_valid_surrogate():
    assert sc.check('192.168.1.1', 'IPV4') == sc.VALID
    assert sc.check('999.1.1.1', 'IPV4') == sc.NOT_AN_ADDRESS


@pytest.mark.parametrize('surrogate,expected', [
    ('22. Julio 1959', 'reformatted'), ('22. Juli 1959', 'reformatted'), ('23. Julio 1959', 'unrelated')])
def test_a_date_in_another_language_than_the_document_is_still_read(surrogate, expected):
    match = rc.match_profile(surrogate, 'DOB', [{'date_of_birth': '22 Jul 1959'}], language='de')
    assert match.category == expected


def test_empty_profile_list_counts_as_unrelated_with_no_field():
    # pii_masker keeps a span whose document has a profile row that parses to nothing; only a missing one is skipped.
    result = shape([dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org', profiles=[]),
                    dict(scrubber='regen_final', label='EMAIL', surrogate='ben@northwind.org')])
    assert list(result['conditioning'].category) == ['unrelated']
    summary = result['conditioning_summary'].set_index(['scrubber', 'label'])
    assert summary.loc[('regen_final', 'all'), 'no_field'] == 1


def test_value_ranks_have_a_pooled_all_kinds_row():
    rows = [dict(scrubber='regen_final', label='EMAIL', surrogate='a@b.org'),
            dict(scrubber='regen_final', label='EMAIL', surrogate='a@b.org'),
            dict(scrubber='regen_final', label='IPV4', surrogate='8.8.8.8')]
    ranks = shape(rows)['value_ranks']
    pooled = ranks[ranks.label == 'all']
    assert list(pooled.value) == ['a@b.org', '8.8.8.8']
    assert pooled.spans.tolist() == [2, 1] and pooled.share.sum() == pytest.approx(1)

