"""Tests for the name-to-email pattern taxonomy and its divergence measure."""

import json
import math

import numpy as np
import pytest

from src.detection_bench.pii_quality import email_patterns, gazetteers

# Every one of these is a pair measured in a real source or produced by a generator whose code we
# can read, rather than one invented to suit the classifier.
SHAPE_CASES = [
    # PubMed, `pubmed26n1334.xml.gz`.
    ("Jian Chen", "jchen@jiangnan.edu.cn", email_patterns.INITIAL_FAMILY),
    ("Xin Guan", "guanxin@jiangnan.edu.cn", email_patterns.FAMILY_GIVEN),
    ("Ying Li", "liying_helen@163.com", email_patterns.FAMILY_GIVEN),
    ("Lida Zhu", "ldzhu@mail.hzau.edu.cn", email_patterns.INITIAL_FAMILY),
    # `contact_profiles.name_derived_email`, all five templates.
    ("Ada Lovelace", "ada.lovelace@proton.me", email_patterns.GIVEN_FAMILY),
    ("Ada Lovelace", "a.lovelace@proton.me", email_patterns.INITIAL_FAMILY),
    ("Ada Lovelace", "adalovelace@proton.me", email_patterns.GIVEN_FAMILY),
    ("Ada Lovelace", "lovelace.a@proton.me", email_patterns.FAMILY_INITIAL),
    ("Ada Lovelace", "adalovelace42@proton.me", email_patterns.GIVEN_FAMILY),
    # Observed in the corpora.
    ("Aime Artenoglu Bantel", "aimeartenoglubantel04@outlook.com", email_patterns.GIVEN_FAMILY),
    ("Renaud Pyringer", "pyringer.r@protonmail.com", email_patterns.FAMILY_INITIAL),
    ("Britten Kim", "britten.kim1952@gmail.com", email_patterns.GIVEN_FAMILY),
    # A tussenvoegsel belongs to the family name, not to the middle of the record.
    ("Simeon Van Rembrandt", "svanrembrandt1f@tuttocitta.it", email_patterns.INITIAL_FAMILY),
    ("Ada Lovelace", "al@ox.ac.uk", email_patterns.INITIALS),
    ("Ada Lovelace", "lovelac@bt.com", email_patterns.TRUNCATED),
    ("Ada Lovelace", "lovelace@bt.com", email_patterns.FAMILY_ONLY),
    ("Ada Lovelace", "ada@bt.com", email_patterns.GIVEN_ONLY),
    ("Jahn Kiflezgi", "SAL1957@hotmail.com", email_patterns.OPAQUE),
]

# A Latin address beside a non-Latin name is a transliteration, not a stranger.
TRANSLITERATION_CASES = [
    ("Иван Петров", "ivan.petrov@yandex.ru", email_patterns.GIVEN_FAMILY),
    ("Пётр Волков", "volkov.p@mail.ru", email_patterns.FAMILY_INITIAL),
    ("Иван Петров", "xq9931@yandex.ru", email_patterns.CROSS_SCRIPT),
    ("北京 明", "zhangwei@163.com", email_patterns.CROSS_SCRIPT),
]

DOMAIN_CASES = [
    ("a@gmail.com", email_patterns.FREEMAIL),
    ("a@hotmail.co.uk", email_patterns.FREEMAIL),
    ("a@yahoo.co.jp", email_patterns.FREEMAIL),
    ("a@163.com", email_patterns.FREEMAIL),
    ("a@mit.edu", email_patterns.ACADEMIC),
    ("a@ox.ac.uk", email_patterns.ACADEMIC),
    ("a@jiangnan.edu.cn", email_patterns.ACADEMIC),
    ("a@example.com", email_patterns.RESERVED),
    ("a@acme-industries.io", email_patterns.OTHER),
]


@pytest.mark.parametrize(("name", "address", "expected"), SHAPE_CASES)
def test_shape(name, address, expected):
    assert email_patterns.classify_shape(name, address) == expected


@pytest.mark.parametrize(("name", "address", "expected"), TRANSLITERATION_CASES)
def test_shape_across_scripts(name, address, expected):
    assert email_patterns.classify_shape(name, address) == expected


@pytest.mark.parametrize(("address", "expected"), DOMAIN_CASES)
def test_domain_class(address, expected):
    assert email_patterns.classify_domain(address) == expected


def test_non_latin_name_is_not_emptied_by_folding():
    """The `[^0-9a-z]` fold deleted every non-Latin script and silently made everything OPAQUE."""
    for name in ("الرياض", "北京", "Москва", "Αθήνα"):
        assert email_patterns.fold(name) != ""


@pytest.mark.parametrize(
    ("address", "separator", "digits"),
    [
        ("ada.lovelace@x.com", "dot", "none"),
        ("ada_lovelace@x.com", "underscore", "none"),
        ("ada-lovelace@x.com", "hyphen", "none"),
        ("ada.lovelace_2@x.com", "mixed", "1-2"),
        ("adalovelace@x.com", "none", "none"),
        ("adalovelace1952@x.com", "none", "3-4"),
        ("adalovelace123456@x.com", "none", "5+"),
    ],
)
def test_decoration(address, separator, digits):
    decoration = email_patterns.classify_decoration("Ada Lovelace", address)
    assert (decoration.separator, decoration.digits) == (separator, digits)


def test_extra_alpha_only_counts_when_a_name_matched():
    """For an address carrying no name material the leftover is everything, which says nothing."""
    assert email_patterns.classify_decoration("Ying Li", "liying_helen@163.com").extra_alpha is True
    assert email_patterns.classify_decoration("Jahn Kiflezgi", "SAL1957@x.com").extra_alpha is False


@pytest.fixture
def name_gazetteer(tmp_path_factory, monkeypatch, isolate_reference_data):
    """A miniature given/family name set, so the FOREIGN_NAME branch can actually fire."""
    directory = tmp_path_factory.mktemp("names")
    monkeypatch.setattr(gazetteers, "REFERENCE_DIR", directory)
    np.save(directory / f"{gazetteers.GIVEN_NAMES}.npy", gazetteers.build_set(["casandra", "peter"]))
    np.save(directory / f"{gazetteers.FAMILY_NAMES}.npy", gazetteers.build_set(["dach", "stewart"]))
    gazetteers.load_set.cache_clear()
    yield directory
    gazetteers.load_set.cache_clear()


def test_foreign_name_is_separated_from_opaque(name_gazetteer):
    """A local part naming somebody else is a mispaired identity; an opaque handle is not."""
    assert email_patterns.classify_shape("Maxine Braun", "Casandra.Dach@hotmail.com") == email_patterns.FOREIGN_NAME
    # `pstewart` is somebody's initial-plus-family, which only shows up if the run is retried
    # without its leading character.
    assert email_patterns.classify_shape("Russell Mejia", "pstewart@example.com") == email_patterns.FOREIGN_NAME
    assert email_patterns.classify_shape("Jahn Kiflezgi", "SAL1957@hotmail.com") == email_patterns.OPAQUE


def test_cross_script_is_never_reported_as_a_mispaired_identity(name_gazetteer):
    """A non-Latin name cannot align against a Latin address, so neither verdict would be earned."""
    assert email_patterns.classify_shape("Иван Петров", "casandra.dach@x.com") == email_patterns.CROSS_SCRIPT


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ({"a": 1, "b": 1}, {"a": 1, "b": 1}, 0.0),
        ({"a": 2, "b": 2}, {"a": 1, "b": 1}, 0.0),
        ({"a": 1}, {"b": 1}, 1.0),
    ],
)
def test_jensen_shannon(left, right, expected):
    assert email_patterns.jensen_shannon(left, right) == pytest.approx(expected)


def test_jensen_shannon_is_symmetric():
    left, right = {"a": 7, "b": 2, "c": 1}, {"a": 1, "b": 1, "d": 8}
    assert email_patterns.jensen_shannon(left, right) == pytest.approx(email_patterns.jensen_shannon(right, left))


def test_jensen_shannon_is_undefined_for_an_empty_side():
    assert math.isnan(email_patterns.jensen_shannon({}, {"a": 1}))


def test_support_coverage_catches_a_narrow_generator():
    """A corpus can sit at a low divergence while only ever emitting the two commonest shapes."""
    reference = {"a": 40, "b": 30, "c": 20, "d": 10}
    assert email_patterns.support_coverage({"a": 1, "b": 1}, reference) == pytest.approx(0.5)
    assert email_patterns.support_coverage({"a": 1, "b": 1, "c": 1, "d": 1}, reference) == pytest.approx(1.0)


def test_slice_shapes_pools_over_a_none_axis():
    counts = {
        "PL|freemail|given.family": 3,
        "PL|academic|given.family": 5,
        "DE|freemail|opaque": 7,
    }
    assert email_patterns.slice_shapes(counts, "PL", None) == {"given.family": 8}
    assert email_patterns.slice_shapes(counts, "PL", "freemail") == {"given.family": 3}
    assert email_patterns.slice_shapes(counts, None, None) == {"given.family": 8, "opaque": 7}


def test_load_reference_is_absent_until_it_is_built(isolate_reference_data, tmp_path, monkeypatch):
    monkeypatch.setattr(gazetteers, "REFERENCE_DIR", tmp_path)
    email_patterns.load_reference.cache_clear()
    assert email_patterns.load_reference() is None
    (tmp_path / email_patterns.REFERENCE_NAME).write_text(json.dumps({"totals": {"PL": 1}}), encoding="utf-8")
    email_patterns.load_reference.cache_clear()
    assert email_patterns.load_reference()["totals"] == {"PL": 1}
    email_patterns.load_reference.cache_clear()
