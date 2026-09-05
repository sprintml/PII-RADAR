"""Arithmetic, exact competitors, and gradients for semantic format losses."""

import itertools

import pytest
import torch

from src.edit_regen.format_verification.search import best_luhn_paths, best_modular_paths, semantic_paths, semantic_paths_batched
from src.edit_regen.format_verification.semantics import luhn_remainder, semantic_valid


@pytest.fixture(scope="module", autouse=True)
def small_tensor_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("credit_card_number", "4111 1111-1111 1111", True),
        ("credit_card_number", "4111111111111112", False),
        ("credit_card_number", "1234", None),
        ("iban", "gb82 WEST 1234 5698 7654 32", True),
        ("iban", "GB83WEST12345698765432", False),
        ("iban", "GB82-WEST-12345698765432", None),
        ("date_of_birth", "2000-02-29", True),
        ("date_of_birth", "1900-02-29", False),
        ("date_of_birth", "0000-02-28", False),
        ("date_of_birth", "12/31/2024", True),
        ("date_of_birth", "31/12/2024", True),
        ("date_of_birth", "12-31-2024", False),
        ("date_of_birth", "31.12.2024", True),
        ("date_of_birth", "29 Feb 2024", True),
        ("date_of_birth", "29 Foo 2024", False),
        ("date_of_birth", "February 29, 2023", False),
        ("date_of_birth", "29/Feb/2024", None),
        ("card_expiry", "01/00", True),
        ("card_expiry", "12/9999", True),
        ("card_expiry", "00/27", False),
        ("card_expiry", "13/27", False),
        ("cvv", "000", True),
        ("cvv", "9999", True),
        ("cvv", "12a", False),
        ("cvv", "12", None),
        ("ip_address", "0.255.10.1", True),
        ("ip_address", "256.1.2.3", False),
        ("ip_address", "01.2.3.4", False),
        ("ip_address", "2001:db8::1", True),
        ("ip_address", "2001:gg8::1", False),
        ("ip_address", "::ffff:192.168.1.255", True),
        ("ip_address", "fe80::1%eth0", None),
        ("mac_address", "01:ab:CD:12:34:56", True),
        ("mac_address", "01ab.CD12.3456", True),
        ("mac_address", "01abCD123456", True),
        ("mac_address", "01:az:CD:12:34:56", False),
        ("email", "a@b.com", True),
        ("email", "a[at]b[dot]com", True),
        ("email", "a(at)b.com", True),
        ("email", "a[xx]b.com", False),
        ("email", "a@b..com", False),
        ("email", "a@b", False),
        ("email", "@b.com", False),
        ("email", "a@b com", False),
        ("national_id", "123456789", None),
    ],
)
def test_shared_semantic_validity(field, value, expected):
    assert semantic_valid(field, value) is expected


def _exhaustive(field, target, fragments, seed=19):
    generator = torch.Generator().manual_seed(seed)
    scores = [torch.randn(len(alternatives), generator=generator, dtype=torch.float64) for alternatives in fragments]
    result = semantic_paths(field, target, fragments, scores)
    maxima = {True: None, False: None}
    for path in itertools.product(*(range(len(alternatives)) for alternatives in fragments)):
        value = "".join(alternatives[index] for alternatives, index in zip(fragments, path, strict=True))
        validity = semantic_valid(field, value)
        # An unsupported candidate is still outside the valid language.
        valid = validity is True
        score = sum(float(logits[index]) for logits, index in zip(scores, path, strict=True))
        if maxima[valid] is None or score > maxima[valid][0]:
            maxima[valid] = score, path
    assert result.valid is not None, result
    for is_valid, path in ((True, result.valid), (False, result.invalid)):
        if maxima[is_valid] is None:
            assert path is None
            continue
        assert path is not None, result
        actual = sum(float(logits[index]) for logits, index in zip(scores, path, strict=True))
        assert actual == pytest.approx(maxima[is_valid][0], abs=1e-10)
        decoded = "".join(alternatives[index] for alternatives, index in zip(fragments, path, strict=True))
        assert (semantic_valid(field, decoded) is True) is is_valid
    return result


@pytest.mark.parametrize("seed", [7, 19, 41])
def test_luhn_competitors_are_exact_for_multi_digit_fragments(seed):
    _exhaustive("credit_card_number", "4111 1111 1111 1111", (
        ("4111", "5112"), (" ",), ("1111", "2278"), (" ",),
        ("1111", "3928"), (" ",), ("1111", "4222", "7829"),
    ), seed)


@pytest.mark.parametrize("seed", [3, 19, 44])
def test_iban_competitors_include_whole_letter_token_alternatives(seed):
    _exhaustive("iban", "GB82 WEST 1234 5698 7654 32", (
        ("GB", "DE", "ZZ"), ("8", "1"), ("2", "4"), (" ",),
        ("WEST", "ABCD", "WXYZ"), (" ",), ("1234", "9012"), (" ",),
        ("5698", "1111"), (" ",), ("7654", "9999"), (" ",), ("32", "77"),
    ), seed)


def test_iban_rotation_can_cut_through_a_token_without_splitting_its_score():
    _exhaustive("iban", "GB82WEST12345698765432", (
        ("GB82WEST", "DE19ABCD"), ("12345698", "01234567"), ("765432", "222222"),
    ))


@pytest.mark.parametrize("seed", [5, 17, 21])
def test_calendar_paths_respect_leap_years_and_ambiguous_slash_union(seed):
    _exhaustive("date_of_birth", "29/02/2000", (
        ("29", "02", "12", "00", "31"), ("/",),
        ("02", "12", "29", "00", "31"), ("/",),
        ("2000", "1900", "2023", "2024", "0000"),
    ), seed)


def test_dotted_calendar_dates_and_year_first_dates():
    _exhaustive("date_of_birth", "29.02.2000", (
        ("29", "28", "30", "00"), (".",), ("02", "04", "00"), (".",), ("2000", "1900"),
    ))
    _exhaustive("date_of_birth", "2000-02-29", (
        ("2000", "1900", "0000"), ("-",), ("02", "04", "00"), ("-",), ("29", "31", "00"),
    ))


def test_named_month_search_finds_invalid_words_and_cross_token_combinations():
    _exhaustive("date_of_birth", "29 Feb 2000", (
        ("29", "30", "00"), (" ",), ("F", "M", "J"), ("eb", "ar", "ay", "un"),
        (" ",), ("2000", "1900", "0000"),
    ))
    _exhaustive("date_of_birth", "February 29, 2000", (
        ("Febr", "Janu", "Xxxx"), ("uary", "xxxx"), (" ",), ("29", "31", "00"),
        (", ",), ("2000", "1900"),
    ))


def test_expiry_month_and_ipv4_octet_competitors_are_exact():
    _exhaustive("card_expiry", "02/27", (("0", "1", "9"), ("2", "0", "9"), ("/",), ("27", "99")))
    _exhaustive("ip_address", "199.168.1.255", (
        ("1", "2", "9"), ("9", "0"), ("9", "5"), (".",),
        ("168", "999", "001"), (".",), ("1", "9"), (".",), ("255", "256", "000"),
    ))


def test_ipv6_hex_and_embedded_ipv4_paths_are_exact():
    _exhaustive("ip_address", "2001:db8::1", (("2001", "9999"), (":",), ("db", "ff", "gg"), ("8",), ("::",), ("1", "9")))
    _exhaustive("ip_address", "::ffff:199.1.2.255", (
        ("::",), ("ffff", "gggg"), (":",), ("1", "2"), ("9", "0"), ("9", "5"),
        (".",), ("1",), (".",), ("2",), (".",), ("255", "999"),
    ))


def test_email_obfuscation_markers_and_hex_restrictions_are_exact():
    _exhaustive("email", "name[at]mail[dot]com", (
        ("name", "abcd"), ("[",), ("at", "xx"), ("]",), ("mail", "abcd"),
        ("[",), ("d", "a"), ("ot", "bc"), ("]",), ("com", "xyz"),
    ))
    _exhaustive("email", "a(at)b.com", (("a", "x"), ("(",), ("at", "xy"), (")",), ("b", "y"), (".",), ("com", "xyz")))
    _exhaustive("mac_address", "aa:bb:00:11:22:33", (("aa", "zz"), (":",), ("bb", "gg"), (":00:11:22:33",)))


def test_vacuous_and_invalid_target_coverage_are_explicit():
    fragments = (tuple("0123456789"),) * 3
    scores = [torch.randn(10) for _ in fragments]
    cvv = semantic_paths("cvv", "123", fragments, scores)
    assert cvv.valid is not None and cvv.invalid is None
    assert cvv.reason == "no_invalid_candidate"
    assert semantic_paths("cvv", "12x", fragments, scores).reason == "invalid_target"
    assert semantic_paths("cvv", "12", fragments, scores).reason == "unsupported_layout"
    # Every candidate has a valid simple email shape; no negative is fabricated.
    simple = _exhaustive("email", "a@b.com", (("a", "x"), ("@",), ("b", "y"), (".",), ("com", "xyz")))
    assert simple.reason == "no_invalid_candidate"


def test_short_luhn_helper_matches_exhaustive_enumeration():
    scores = torch.randn(2, 3, 10, generator=torch.Generator().manual_seed(491), dtype=torch.float64)
    positive, negative = best_luhn_paths(scores)
    all_paths = torch.tensor(list(itertools.product(range(10), repeat=3)))
    mask = torch.tensor([luhn_remainder("".join(map(str, path))) == 0 for path in all_paths.tolist()])
    for batch in range(2):
        path_scores = scores[batch][torch.arange(3), all_paths].sum(-1)
        assert scores[batch][torch.arange(3), positive[batch]].sum() == path_scores[mask].max()
        assert scores[batch][torch.arange(3), negative[batch]].sum() == path_scores[~mask].max()
    assert not positive.requires_grad and not negative.requires_grad


def test_luhn_margin_has_the_expected_and_numerically_correct_gradient():
    logits = torch.randn(1, 2, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(51), requires_grad=True)

    def margin_loss(values):
        positive, negative = best_luhn_paths(values)
        return (100 + values.gather(-1, negative[..., None]).sum() - values.gather(-1, positive[..., None]).sum()).relu()

    assert torch.autograd.gradcheck(margin_loss, (logits,), eps=1e-6, atol=1e-5)
    positive, negative = best_luhn_paths(logits)
    margin_loss(logits).backward()
    expected = torch.zeros_like(logits)
    expected.scatter_add_(-1, negative[..., None], torch.ones_like(negative[..., None], dtype=logits.dtype))
    expected.scatter_add_(-1, positive[..., None], -torch.ones_like(positive[..., None], dtype=logits.dtype))
    assert torch.equal(logits.grad, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_batched_iban_search_matches_exhaustive_scores(device):
    target = "GB82WEST12345698765432"
    fragments = (("GB", "DE"), ("82", "19"), ("WEST", "ABCD"), ("12345698", "01234567"), ("765432", "222222"))
    generator = torch.Generator().manual_seed(43)
    scores = [torch.randn(4, len(options), generator=generator, dtype=torch.float64).to(device) for options in fragments]
    positive, negative, exists = best_modular_paths("iban", fragments, scores)
    paths = list(itertools.product(*(range(len(options)) for options in fragments)))
    for row in range(4):
        maxima = {True: -float("inf"), False: -float("inf")}
        for path in paths:
            value = "".join(options[index] for options, index in zip(fragments, path, strict=True))
            valid = semantic_valid("iban", value)
            score = sum(float(logits[row, index]) for logits, index in zip(scores, path, strict=True))
            maxima[valid] = max(maxima[valid], score)
        for validity, selected in ((True, positive[row]), (False, negative[row])):
            score = sum(float(logits[row, index]) for logits, index in zip(scores, selected, strict=True))
            assert score == pytest.approx(maxima[validity], abs=1e-10)
        assert bool(exists[row])
    assert semantic_valid("iban", target)


def test_batched_modular_search_reports_absent_negative_and_keeps_gather_safe():
    fragments = (("GB82WEST12345698765432",),)
    positive, negative, exists = best_modular_paths("iban", fragments, [torch.randn(2, 1)])
    assert not bool(exists.any())
    assert torch.equal(positive, torch.zeros(2, 1, dtype=torch.long))
    assert torch.equal(negative, positive)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("field,target,fragments", [
    ("date_of_birth", "29/02/2000", (("29", "02", "12", "00"), ("/",), ("02", "12", "29", "00"), ("/",), ("2000", "1900", "2023", "0000"))),
    ("date_of_birth", "29 Feb 2000", (("29", "30", "00"), (" ",), ("F", "M", "J"), ("eb", "ar", "ay", "un"), (" ",), ("2000", "1900", "0000"))),
    ("date_of_birth", "February 29, 2000", (("Febr", "Janu", "Xxxx"), ("uary", "xxxx"), (" ",), ("29", "31", "00"), (", ",), ("2000", "1900"))),
    ("card_expiry", "02/27", (("0", "1", "9"), ("2", "0", "9"), ("/",), ("27", "99"))),
    ("ip_address", "199.168.1.255", (("1", "2", "9"), ("9", "0"), ("9", "5"), (".",), ("168", "999", "001"), (".",), ("1", "9"), (".",), ("255", "256", "000"))),
    ("ip_address", "2001:db8::1", (("2001", "9999"), (":",), ("db", "ff", "gg"), ("8",), ("::",), ("1", "9"))),
    ("ip_address", "::ffff:199.1.2.255", (("::",), ("ffff", "gggg"), (":",), ("1", "2"), ("9", "0"), ("9", "5"), (".",), ("1",), (".",), ("2",), (".",), ("255", "999"))),
    ("mac_address", "aa:bb:00:11:22:33", (("aa", "zz"), (":",), ("bb", "gg"), (":00:11:22:33",))),
    ("email", "a[at]b[dot]com", (("a", "x"), ("[",), ("at", "xy"), ("]",), ("b", "y"), ("[",), ("dot", "abc"), ("]",), ("com", "xyz"))),
    ("email", "a@b.com", (("a", "x"), ("@",), ("b", "y"), (".",), ("com", "xyz"))),
    ("cvv", "123", (tuple("0123456789"),) * 3),
])
def test_batched_semantic_search_matches_individually_verified_searches(device, field, target, fragments):
    generator = torch.Generator().manual_seed(172)
    scores = [torch.randn(3, len(options), generator=generator, dtype=torch.float64).to(device) for options in fragments]
    positive, negative, exists = semantic_paths_batched(field, target, fragments, scores)
    for row in range(3):
        individual = semantic_paths(field, target, fragments, [score[row] for score in scores])
        assert bool(exists[row]) is (individual.invalid is not None)
        for valid, selected, expected in ((True, positive[row], individual.valid), (False, negative[row], individual.invalid)):
            if expected is None:
                assert torch.equal(negative[row], positive[row])
                continue
            actual_score = sum(float(score[row, index]) for score, index in zip(scores, selected, strict=True))
            expected_score = sum(float(score[row, index]) for score, index in zip(scores, expected, strict=True))
            assert actual_score == pytest.approx(expected_score, abs=1e-10)
            value = "".join(options[index] for options, index in zip(fragments, selected.tolist(), strict=True))
            assert (semantic_valid(field, value) is True) is valid


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_luhn_search_matches_cpu():
    logits = torch.randn(3, 16, 10, generator=torch.Generator().manual_seed(184))
    cpu = best_luhn_paths(logits)
    gpu = best_luhn_paths(logits.cuda())
    assert all(torch.equal(left, right.cpu()) for left, right in zip(cpu, gpu, strict=True))


def test_component_tables_are_shared_across_field_layouts():
    from src.edit_regen.format_verification.search import _component_spec

    digits = tuple("0123456789")
    iso = (digits,) * 4 + (("-",),) + (digits,) * 2 + (("-",),) + (digits,) * 2
    named = (digits,) * 2 + ((" ",), ("Feb", "Mar", "Foo"), (" ",)) + (digits,) * 4
    left = _component_spec(iso, (0, 4), "year")
    right = _component_spec(named, (7, 11), "year")
    assert left.positions == (0, 1, 2, 3)
    assert right.positions == (5, 6, 7, 8)
    assert left.arrays is right.arrays
    # A new equal-by-content domain is still correct and cannot alias a stale
    # cache entry by object-id reuse: cache keys hold the original tuples.
    cloned = tuple(tuple(list(domain)) for domain in iso)
    other = _component_spec(cloned, (0, 4), "year")
    assert all(torch.equal(a, b) for a, b in zip(left.arrays.cpu, other.arrays.cpu, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("length", [1, 2, 3, 15, 16, 19, 32])
@pytest.mark.parametrize("ties", [False, True])
def test_fused_luhn_matches_reference_paths(length, ties):
    generator = torch.Generator().manual_seed(529 + length)
    scores = (torch.randint(-1, 2, (3, length, 10), generator=generator).float() if ties
              else torch.randn(3, length, 10, generator=generator))
    expected = best_luhn_paths(scores)
    actual = best_luhn_paths(scores.cuda())
    assert all(torch.equal(left, right.cpu()) for left, right in zip(expected, actual, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("kind,fragments", [
    ("iban", (("GB", "DE"), ("82", "19"), ("WEST", "ABCD"), ("12345698", "01234567"), ("765432", "222222"))),
    ("iban", (("GB82WEST12345698765432",),)),
    ("luhn", (("4111", "5112"), (" ",), ("1111", "2278"), (" ",), ("1111", "3928"), (" ",), ("1111", "4222", "7829"))),
])
def test_fused_modular_matches_reference_paths(kind, fragments, ties):
    generator = torch.Generator().manual_seed(951)
    scores = [torch.randint(-1, 2, (3, len(options)), generator=generator).float() if ties
              else torch.randn(3, len(options), generator=generator) for options in fragments]
    expected = best_modular_paths(kind, fragments, scores)
    actual = best_modular_paths(kind, fragments, [score.cuda() for score in scores])
    assert all(torch.equal(left, right.cpu()) for left, right in zip(expected, actual, strict=True))
