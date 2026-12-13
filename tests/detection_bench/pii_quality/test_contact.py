"""The e-mail and telephone patterns the benchmark's shape checks share."""

import pytest

from src.detection_bench.pii_quality.checks.contact import (
    AT_TOKEN_RE,
    DOT_TOKEN_RE,
    FICTIONAL_NANP_RE,
    SPACED_SEPARATOR_RE,
    registrable_suffix,
)


def test_the_suffix_list_is_used_offline():
    """The PSL snapshot must be used offline, or every process would fetch it."""
    from src.detection_bench.pii_quality.checks.contact import _EXTRACT

    assert _EXTRACT.suffix_list_urls == ()


@pytest.mark.parametrize(
    "host, suffix", [("www.bbc.co.uk", "co.uk"), ("proton.me", "me"), ("host.invalidtld", "")]
)
def test_registrable_suffix(host, suffix):
    assert registrable_suffix(host) == suffix


@pytest.mark.parametrize(
    "value, fictional",
    [("+1-212-555-0142", True), ("(212) 555-0199", True), ("(773) 243-2086", False), ("+1-212-555-0200", False)],
)
def test_fictional_nanp_range(value, fictional):
    assert bool(FICTIONAL_NANP_RE.match(value)) is fictional


@pytest.mark.parametrize(
    "value, recovered",
    [
        ("paulmorales [AT] outlook.com", "paulmorales@outlook.com"),
        ("crossrebecca@example . com", "crossrebecca@example.com"),
        ("bpmgy190 @ gmail.com", "bpmgy190@gmail.com"),
        ("joshua dot schwartz at hotmail dot com", "joshua.schwartz@hotmail.com"),
        ("destiny36 AT example.com", "destiny36@example.com"),
        ("morrisonstephen[at]example.org", "morrisonstephen@example.org"),
        ("jizap208 (at) hotmail.com", "jizap208@hotmail.com"),
        ("no-at-sign.com", "no-at-sign.com"),
    ],
)
def test_every_obfuscation_style_in_the_corpora_is_recovered(value, recovered):
    rewritten = DOT_TOKEN_RE.sub(".", AT_TOKEN_RE.sub("@", value))
    assert SPACED_SEPARATOR_RE.sub(r"\1", rewritten).strip() == recovered
