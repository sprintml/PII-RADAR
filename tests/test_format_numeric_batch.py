"""Exact numeric batching across fields, widths, layouts and dtype fallbacks."""

import string

import pytest
import torch

from src.edit_regen.format_verification.catalog import TokenShapeCatalog
from src.edit_regen.format_verification.numeric_search import NumericBatchSearch, NumericRequest
from src.edit_regen.format_verification.search import semantic_paths_batched


class _Tokenizer:
    all_special_ids = [0]

    def __init__(self, reverse_digits=False):
        alphabet = string.printable
        if reverse_digits:
            alphabet = string.digits[::-1] + alphabet[10:]
        self.texts = ("<eos>", *alphabet)
        self.vocab = {text: index for index, text in enumerate(self.texts)}

    def get_vocab(self):
        return self.vocab

    def encode(self, value, add_special_tokens=False):
        return [self.vocab[character] for character in value]

    def decode(self, ids, **kwargs):
        return "".join(self.texts[index] for index in ids)


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


_CASES = [
    ("card_expiry", "02/27"), ("card_expiry", "12-2000"),
    ("ip_address", "1.2.3.4"), ("ip_address", "199.168.1.255"),
    ("ip_address", "0.10.99.250"),
    ("date_of_birth", "2000-02-29"), ("date_of_birth", "1900-2-28"),
    ("date_of_birth", "29/02/2000"), ("date_of_birth", "2/29/2024"),
    ("date_of_birth", "29.2.2024"), ("date_of_birth", "9/9/2024"),
]


def _requests(tokenizer, catalog, cases=_CASES):
    requests = []
    for index, (field, target) in enumerate(cases):
        alternatives = tuple(catalog.alternatives(token) for token in tokenizer.encode(target))
        # Interleave several fields within rows and vary their decoder offsets.
        start = 2 + (index // 3) * 16
        requests.append(NumericRequest(index % 3, field, target,
                                       tuple(range(start, start + len(alternatives))), alternatives,
                                       tuple(domain.texts for domain in alternatives)))
    return requests


def _reference(logits, requests, catalog):
    outputs = []
    for request in requests:
        allowed = [catalog.ids_on(domain, logits.device) for domain in request.alternatives]
        scores = [logits[request.row, position, ids][None] for position, ids in zip(request.positions, allowed, strict=True)]
        positive, negative, exists = semantic_paths_batched(request.field, request.target, request.fragments, scores)
        outputs.append((torch.stack([ids[positive[0, slot]] for slot, ids in enumerate(allowed)]),
                        torch.stack([ids[negative[0, slot]] for slot, ids in enumerate(allowed)]), exists[0]))
    return torch.cat([item[0] for item in outputs]), torch.cat([item[1] for item in outputs]), torch.stack([item[2] for item in outputs])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("reverse_digits", [False, True])
def test_numeric_batch_matches_reference_paths(device, dtype, ties, reverse_digits):
    tokenizer = _Tokenizer(reverse_digits)
    catalog = TokenShapeCatalog(tokenizer)
    requests = _requests(tokenizer, catalog)
    generator = torch.Generator().manual_seed(4901)
    logits = (torch.randint(-2, 3, (3, 80, catalog.vocab_size), generator=generator).to(dtype) if ties
              else torch.randn(3, 80, catalog.vocab_size, generator=generator).to(dtype)).to(device)
    result = NumericBatchSearch(catalog).compute(logits, requests)
    expected = _reference(logits, requests, catalog)
    assert result.request_indices == tuple(range(len(requests)))
    assert result.offsets[0] == 0 and result.offsets[-1] == sum(len(request.positions) for request in requests)
    assert result.positions.tolist() == [position for request in requests for position in request.positions]
    assert torch.equal(result.exists, expected[2])
    assert torch.equal(result.valid_ids, expected[0])
    assert torch.equal(result.invalid_ids, expected[1])
    assert not result.valid_ids.requires_grad
    # A single-digit IPv4 layout has no invalid octet candidate at all.
    assert not bool(result.exists[2])


def test_numeric_search_exposes_named_month_and_ipv6_for_reference_fallback():
    tokenizer = _Tokenizer()
    catalog = TokenShapeCatalog(tokenizer)
    requests = _requests(tokenizer, catalog, [
        ("date_of_birth", "29 Feb 2000"), ("card_expiry", "02/27"),
        ("ip_address", "::ffff:1.2.3.4"), ("ip_address", "2001:db8::1"),
    ])
    result = NumericBatchSearch(catalog).compute(torch.randn(3, 80, catalog.vocab_size), requests)
    assert result.request_indices == (1,)
    assert result.offsets == (0, 5)
    assert result.exists.shape == (1,)


@pytest.mark.parametrize("row,positions", [(3, (0,)), (-1, (0,)), (0, (-1,)), (0, (80,)), (0, ())])
def test_numeric_search_rejects_out_of_range_coordinates(row, positions):
    tokenizer = _Tokenizer()
    catalog = TokenShapeCatalog(tokenizer)
    request = NumericRequest(row, "card_expiry", "02/27", positions, (), ())
    with pytest.raises(ValueError, match="outside"):
        NumericBatchSearch(catalog).compute(torch.zeros(3, 80, catalog.vocab_size), [request])


def test_empty_numeric_batch_is_well_shaped():
    catalog = TokenShapeCatalog(_Tokenizer())
    result = NumericBatchSearch(catalog).compute(torch.zeros(1, 1, catalog.vocab_size), [])
    assert result.offsets == (0,) and result.request_indices == ()
    assert result.positions.shape == result.valid_ids.shape == result.invalid_ids.shape == result.exists.shape == (0,)


def test_digit_aliases_retain_full_domain_reference_fallback():
    class AliasTokenizer(_Tokenizer):
        def __init__(self):
            super().__init__()
            self.alias = len(self.texts)
            self.vocab["digit_alias"] = self.alias

        def decode(self, ids, **kwargs):
            return "".join("2" if index == self.alias else self.texts[index] for index in ids)

    tokenizer = AliasTokenizer()
    catalog = TokenShapeCatalog(tokenizer)
    assert len(catalog.alternatives(catalog.digit_ids[0]).ids) == 11
    requests = _requests(tokenizer, catalog, [("card_expiry", "02/27")])
    logits = torch.zeros(3, 80, catalog.vocab_size)
    logits[:, :, tokenizer.alias] = 100
    result = NumericBatchSearch(catalog).compute(logits, requests)
    assert result.request_indices == ()
    # The old domain search can use the alias, so pruning it would alter both
    # candidate scores and the gradient through the corresponding token logit.
    positive, _, _ = _reference(logits, requests, catalog)
    assert tokenizer.alias in positive.tolist()
