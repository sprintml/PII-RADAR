"""The directory name a cache gets from the options that differ from the defaults."""

import pytest

from src.edit_regen.data.templates import ALL_LANGUAGES, cache_directory_name


@pytest.mark.parametrize("options,suffix", [
    ({}, "openpii_privasis_en_v7"),
    (dict(language=ALL_LANGUAGES), "openpii_privasis_multilingual_v7"),
    (dict(language=ALL_LANGUAGES, renders_per_document=4), "openpii_privasis_multilingual_v7_x4"),
    (dict(upsample_factor=6, seed=7, limit_per_source=500),
     "openpii_privasis_en_v7_upsample6_seed7_limit500"),
    (dict(sources=("openpii",), language="de"), "openpii_de_v7"),
    (dict(language=ALL_LANGUAGES, insert_ip=True, sample_documents=100_000),
     "openpii_privasis_multilingual_v7_ip_n100000"),
    (dict(language=ALL_LANGUAGES, persons=True, prefix_profiles=4),
     "openpii_privasis_multilingual_v7_persons_profiles4"),
    (dict(language=ALL_LANGUAGES, persons=True, prefix_profiles=4, insert_ip=True,
          sample_documents=100_000),
     "openpii_privasis_multilingual_v7_persons_profiles4_ip_n100000"),
], ids=["default", "multilingual", "renders", "upsample_seed_limit", "single_source",
        "ip_sample", "persons", "persons_ip_sample"])
def test_the_cache_directory_names_only_the_options_that_differ(options, suffix):
    assert cache_directory_name(**options).endswith(suffix)
