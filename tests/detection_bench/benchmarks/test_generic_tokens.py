import pytest

from src.detection_bench.benchmarks.entity_replacement import lexical_tokens
from src.detection_bench.benchmarks.generic_tokens import generic_positions, is_generic


@pytest.mark.parametrize('token,label,expected', [
    ('Avenue', 'ADDRESS', True),
    ('avenida', 'STREET', True),
    ('Rue', 'ADDRESS', True),
    ('ul', 'ADDRESS', True),
    ('ถนน', 'ADDRESS', True),
    ('Apt', 'ADDRESS', True),
    ('n.º', 'ADDRESS', True),
    ('CEP', 'ZIPCODE', True),
    ('P.O', 'ADDRESS', True),
    ('the', 'CITY', True),
    ('The', 'CITY', True),
    ('de', 'PERSON_NAME', True),
    # Kept: what a mask has to cover, and the cases the lists must not swallow.
    ('Avenue', 'PERSON_NAME', False),
    ('Street', 'CITY', False),
    ('De', 'PERSON_NAME', False),
    ('Van', 'PERSON_NAME', False),
    ('An', 'PERSON_NAME', False),
    ('Po', 'ADDRESS', False),
    ('NE', 'ADDRESS', False),
    ('Baker', 'ADDRESS', False),
    ('12', 'ADDRESS', False),
    ('B', 'ADDRESS', False),
])
def test_is_generic(token, label, expected):
    assert is_generic(token, label) is expected


def test_generic_positions_are_kept_when_another_span_needs_them():
    text = 'c/o Picabo Street, 12 Oak Street'
    tokens = lexical_tokens(text, 'en')
    name = text.index('Picabo Street')
    second = text.rindex('Street')
    spans = [(name, name + 13, 'PERSON_NAME'), (0, len(text), 'ADDRESS')]
    generic = generic_positions(text, spans, tokens)
    # The first `Street` is the surname inside the name span, so it stays gold; the second is a street-type word.
    assert generic == frozenset(range(second, second + 6))


def test_generic_positions_count_only_the_part_inside_the_span():
    text = 'Rue de la Paix'
    tokens = lexical_tokens(text, 'fr')
    assert generic_positions(text, [(1, 14, 'ADDRESS')], tokens) == frozenset({1, 2, 4, 5, 7, 8})
