import pytest
import torch

from src.edit_regen.format_verification import reachability
from src.edit_regen.format_verification.reachability import semantic_redundant
from src.edit_regen.format_verification.search import semantic_paths


@pytest.mark.parametrize(
    ("field", "target", "fragments"),
    [
        ("cvv", "123", (tuple("0123456789"),) * 3),
        ("cvv", "1234", (("12", "99"), ("34", "00"))),
        ("email", "a@b.com", (("a", "x"), ("@",), ("b", "y"), (".",), ("com", "org"))),
        ("email", "a[at]b[dot]com", (("a", "x"), ("[at]", "[AT]"), ("b", "y"), ("[dot]", "[DOT]"), ("com", "org"))),
        ("email", "a(at)b.com", (("a(", "x("), ("at", "AT"), (")b", ")y"), (".",), ("com", "org"))),
        ("mac_address", "aa:bb:00:11:22:33", (("aa", "ff"), (":",), ("bb", "dd"), (":00:11:22:33",))),
        ("mac_address", "aabb.ccdd.eeff", (("aabb", "AABB"), (".",), ("ccdd", "CCDD"), (".",), ("eeff", "EEFF"))),
    ],
)
def test_redundancy_matches_search_empty_complement(field, target, fragments):
    assert semantic_redundant(field, target, fragments)
    generator = torch.Generator().manual_seed(722)
    scores = [torch.randn(len(domain), generator=generator) for domain in fragments]
    result = semantic_paths(field, target, fragments, scores)
    assert result.valid is not None
    assert result.invalid is None
    assert result.reason == "no_invalid_candidate"


@pytest.mark.parametrize(
    ("field", "target", "fragments"),
    [
        ("cvv", "123", (("1", "x"), ("2", "3"), ("3", "4"))),
        ("email", "a@b.com", (("a", " "), ("@",), ("b",), (".",), ("com",))),
        ("email", "a[at]b.com", (("a[",), ("at", "xx"), ("]b",), (".",), ("com",))),
        ("email", "a[at]b[dot]com", (("a[at]b[",), ("dot", "xxx"), ("]com",))),
        ("email", "a(at)b.com", (("a(",), ("at", "xx"), (")b.com",))),
        ("mac_address", "aa:bb:00:11:22:33", (("aa", "zz"), (":bb:00:11:22:33",))),
    ],
)
def test_redundancy_keeps_real_invalid_competitors(field, target, fragments):
    assert not semantic_redundant(field, target, fragments)
    result = semantic_paths(field, target, fragments, [torch.zeros(len(domain)) for domain in fragments])
    assert result.valid is not None
    assert result.invalid is not None
    assert result.reason is None


@pytest.mark.parametrize(
    ("field", "target", "fragments", "reason"),
    [
        ("cvv", "12", (("1",), ("2",)), "unsupported_layout"),
        ("cvv", "12x", (("1",), ("2",), ("x",)), "invalid_target"),
        ("cvv", "123", (("x",), ("2",), ("3",)), "unsupported_layout"),
        ("email", "", (("a",),), "unsupported_layout"),
        ("email", "a@b", (("a",), ("@",), ("b",)), "invalid_target"),
        ("mac_address", "aa:bb", (("aa",), (":",), ("bb",)), "unsupported_layout"),
        ("mac_address", "zz:bb:00:11:22:33", (("zz:bb:00:11:22:33",),), "invalid_target"),
        ("cvv", "123", (), "unsupported_layout"),
        ("cvv", "123", ((),), "unsupported_layout"),
    ],
)
def test_redundancy_does_not_reclassify_unsupported_or_invalid_inputs(
    field, target, fragments, reason,
):
    assert not semantic_redundant(field, target, fragments)
    result = semantic_paths(field, target, fragments, [torch.zeros(len(domain)) for domain in fragments])
    assert result.reason == reason


@pytest.mark.parametrize(
    ("field", "target", "fragments"),
    [
        ("cvv", "123", (("1", "12"), ("2",), ("3",))),
        ("email", "a[at]b.com", (("a[", "a"), ("at]", "x"), ("b.com",))),
        ("mac_address", "aa:bb:00:11:22:33", (("aa", "aaa"), (":bb:00:11:22:33",))),
    ],
)
def test_redundancy_leaves_mixed_width_domains_to_existing_search(field, target, fragments):
    assert not semantic_redundant(field, target, fragments)
    # These product searches do not reject variable widths. Conservatively
    # declining the shortcut must not turn their result into unsupported_layout.
    result = semantic_paths(field, target, fragments, [torch.zeros(len(domain)) for domain in fragments])
    assert result.valid is not None
    assert result.reason in (None, "no_invalid_candidate")


def test_redundancy_does_not_apply_to_other_fields_or_mismatched_widths():
    assert not semantic_redundant("card_expiry", "12/29", (("12/29",),))
    assert not semantic_redundant("iban", "GB82WEST12345698765432", (("GB82WEST12345698765432",),))
    assert not semantic_redundant("cvv", "123", (("12", "34"),))


def test_redundancy_caches_complete_cpu_proof_across_targets(monkeypatch):
    reachability._semantic_redundant_cached.cache_clear()
    fragments = tuple(tuple(str(digit) for digit in range(10)) for _ in range(3))
    original = reachability._local_masks
    calls = []

    def masks(*args):
        tables = original(*args)
        assert all(mask.device.type == "cpu" for mask in tables.cpu)
        calls.append(args)
        return tables

    monkeypatch.setattr(reachability, "_local_masks", masks)
    assert semantic_redundant("cvv", "123", fragments)
    assert semantic_redundant("cvv", "987", fragments)
    assert len(calls) == 1
