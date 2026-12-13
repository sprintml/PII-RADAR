import pytest

from src.detection_bench.benchmarks.entity_replacement import lexical_tokens
from src.detection_bench.benchmarks.generic_tokens import (
    COUNT_GENERIC_WORDS,
    GENERIC_WORDS_ENV,
    IGNORE_GENERIC_WORDS,
    generic_positions,
    generic_words_policy,
    is_generic,
    scored_generic_positions,
)


@pytest.fixture
def ignore_generic_words(monkeypatch):
    """Score under the `ignore` generic-word policy, where the rule these tests pin is in force."""
    monkeypatch.setenv(GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)


@pytest.mark.usefixtures('ignore_generic_words')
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


@pytest.mark.usefixtures('ignore_generic_words')
def test_generic_positions_are_kept_when_another_span_needs_them():
    text = 'c/o Picabo Street, 12 Oak Street'
    tokens = lexical_tokens(text, 'en')
    name = text.index('Picabo Street')
    second = text.rindex('Street')
    spans = [(name, name + 13, 'PERSON_NAME'), (0, len(text), 'ADDRESS')]
    generic = generic_positions(text, spans, tokens)
    # The first `Street` is the surname inside the name span, so it stays gold; the second is a street-type word.
    assert generic == frozenset(range(second, second + 6))


@pytest.mark.usefixtures('ignore_generic_words')
def test_generic_positions_count_only_the_part_inside_the_span():
    text = 'Rue de la Paix'
    tokens = lexical_tokens(text, 'fr')
    assert generic_positions(text, [(1, 14, 'ADDRESS')], tokens) == frozenset({1, 2, 4, 5, 7, 8})


def test_count_is_the_default_policy(monkeypatch):
    monkeypatch.delenv(GENERIC_WORDS_ENV, raising=False)
    assert generic_words_policy() == COUNT_GENERIC_WORDS


@pytest.mark.parametrize('value', ['', 'Ignore', 'skip'])
def test_an_unknown_policy_raises_and_names_the_variable_and_the_allowed_values(monkeypatch, value):
    monkeypatch.setenv(GENERIC_WORDS_ENV, value)
    with pytest.raises(ValueError, match=GENERIC_WORDS_ENV) as error:
        generic_words_policy()
    assert repr(COUNT_GENERIC_WORDS) in str(error.value) and repr(IGNORE_GENERIC_WORDS) in str(error.value)
    with pytest.raises(ValueError, match=GENERIC_WORDS_ENV):
        scored_generic_positions('Rue de la Paix', [(0, 14, 'ADDRESS')], [(0, 3), (4, 6), (7, 9), (10, 14)])


def test_scored_generic_positions_follow_the_policy_at_every_call(monkeypatch):
    text = 'Rue de la Paix'
    tokens = lexical_tokens(text, 'fr')
    spans = [(0, 14, 'ADDRESS')]
    monkeypatch.setenv(GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)
    assert scored_generic_positions(text, spans, tokens) == generic_positions(text, spans, tokens) != frozenset()
    monkeypatch.setenv(GENERIC_WORDS_ENV, COUNT_GENERIC_WORDS)
    assert scored_generic_positions(text, spans, tokens) == frozenset()
