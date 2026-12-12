"""Which tokens inside a gold span are generic words rather than PII (`benchmarks.generic_tokens`)."""

import pytest

from tests.iclr_eval import builders  # noqa: F401  (skips this module without the iclr-eval extra)
from src.edit_regen.iclr_eval.benchmarks.generic_tokens import is_generic


@pytest.mark.parametrize('token,label,expected', [
    ('Avenue', 'ADDRESS', True), ('Rue', 'ADDRESS', True), ('Apt', 'ADDRESS', True), ('CEP', 'ZIPCODE', True),
    ('The', 'CITY', True), ('de', 'PERSON_NAME', True),
    ('Avenue', 'PERSON_NAME', False), ('Street', 'CITY', False), ('De', 'PERSON_NAME', False),
    ('Van', 'PERSON_NAME', False), ('Po', 'ADDRESS', False), ('12', 'ADDRESS', False)])
def test_is_generic(token, label, expected):
    assert is_generic(token, label) is expected
