"""Tests for the name-to-email shape taxonomy."""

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

@pytest.mark.parametrize(("name", "address", "expected"), SHAPE_CASES)
def test_shape(name, address, expected):
    assert email_patterns.classify_shape(name, address) == expected


@pytest.mark.parametrize(("name", "address", "expected"), TRANSLITERATION_CASES)
def test_shape_across_scripts(name, address, expected):
    assert email_patterns.classify_shape(name, address) == expected


def test_non_latin_name_is_not_emptied_by_folding():
    """The `[^0-9a-z]` fold deleted every non-Latin script and silently made everything OPAQUE."""
    for name in ("الرياض", "北京", "Москва", "Αθήνα"):
        assert email_patterns.fold(name) != ""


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
