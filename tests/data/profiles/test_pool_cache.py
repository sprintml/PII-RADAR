"""Building, reading back and verifying the 10.67M scronion profile-pool cache."""

import json
import shutil
from types import SimpleNamespace

import pytest
from torch.utils.data import ConcatDataset, Subset

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
    resolve_profile_keys,
)
from src.edit_regen.data.profiles.pool import profile_cache_manifests, require_profile_cache
from src.edit_regen.data.profiles.pool_cache import build_pooled_profile_cache, verify_pool_sources
from src.edit_regen.data.profiles.synthesis import CITY_RESAMPLE_NORMALIZER
from src.edit_regen.data.profiles.serialization import render_profile
from src.edit_regen.data.profiles.synthesis import render_row_normalizer
from tests.data.profiles.pool_rows import (
    MOCKAROO_COUNT,
    OURS_COUNT,
    VALIDATION_SIZE,
    PoolSplit,
    pool_row,
    write_pool_parquet,
)


def _decoded_field_values(split, tokenizer, field):
    """Each row's decoded value of one field, keyed by source id."""
    field_id = TEN_M_PROFILE_KEYS.index(field)
    values = {}
    for index in range(len(split)):
        row = split[index]
        ids = [
            token
            for token, role, fid in zip(
                row["input_ids"], row["profile_token_roles"], row["profile_field_ids"]
            )
            if role == PROFILE_TOKEN_ROLE_VALUE and fid == field_id
        ]
        # The value's first token carries the space after ": " in Qwen's
        # vocabulary -- and the colon itself when the value opens with a
        # letter, as an alphanumeric postcode does.
        values[row["source_id"]] = tokenizer.decode(ids).strip().lstrip(":")
    return values


def _copy_subset(pool_cache, tmp_path, name, subset="profiles"):
    copied = tmp_path / name
    shutil.copytree(pool_cache.root / subset, copied)
    return copied


def _rewrite_manifest(directory, edit):
    manifest = json.loads((directory / "manifest.json").read_text())
    edit(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))


def test_cache_manifest_records_the_pool_schema(pool_cache):
    manifest = pool_cache.manifest
    assert manifest["profile_schema"] == "10m-profiles-v2"
    assert manifest["profile_keys"] == list(TEN_M_PROFILE_KEYS)
    assert len(manifest["profile_keys"]) == 21
    assert set(manifest["subsets"]) == {"profiles", "mockaroo_profiles"}


@pytest.mark.parametrize(
    ("subset", "total"), [("profiles", OURS_COUNT), ("mockaroo_profiles", MOCKAROO_COUNT)]
)
def test_splits_are_disjoint_and_exhaustive(open_split, subset, total):
    train = open_split(subset, "train")
    validation = open_split(subset, "validation")
    assert len(validation) == VALIDATION_SIZE
    assert len(train) == total - VALIDATION_SIZE

    train_ids = {train[index]["source_id"] for index in range(len(train))}
    validation_ids = {validation[index]["source_id"] for index in range(len(validation))}
    assert not train_ids & validation_ids
    assert len(train_ids | validation_ids) == total


def test_rows_are_internally_aligned_and_annotated(open_split):
    dataset = open_split("profiles", "train")
    assert dataset.profile_keys == TEN_M_PROFILE_KEYS
    for index in range(len(dataset)):
        row = dataset[index]
        length = len(row["input_ids"])
        assert length == len(row["profile_token_roles"]) == len(row["profile_field_ids"])
        assert length == row["qwen_length"]
        # The profile closes with EOS, which belongs to no field.
        assert row["profile_token_roles"][-1] == PROFILE_TOKEN_ROLE_OTHER
        assert row["profile_field_ids"][-1] == PROFILE_NO_FIELD_ID
        assert all(
            PROFILE_NO_FIELD_ID <= field_id < len(TEN_M_PROFILE_KEYS)
            for field_id in row["profile_field_ids"]
        )
        # Structural tokens carry a field; everything else carries none.
        for role, field_id in zip(row["profile_token_roles"], row["profile_field_ids"]):
            if role == PROFILE_TOKEN_ROLE_OTHER:
                assert field_id == PROFILE_NO_FIELD_ID
            else:
                assert field_id >= 0


def test_sparse_mockaroo_rows_omit_their_null_fields(open_split):
    dataset = open_split("mockaroo_profiles", "train")
    absent = {TEN_M_PROFILE_KEYS.index("state"), TEN_M_PROFILE_KEYS.index("national_id")}
    present = {
        field_id
        for index in range(len(dataset))
        for field_id in dataset[index]["profile_field_ids"]
    }
    assert not (present & absent)
    assert TEN_M_PROFILE_KEYS.index("region") in present


def test_the_split_is_reproducible_from_the_seed(pool_cache, open_split, tmp_path):
    rebuilt = tmp_path / "again"
    build_pooled_profile_cache(
        cache_path=rebuilt, source_root=pool_cache.source, subsets=("profiles",),
        validation_size=VALIDATION_SIZE, split_seed=123, workers=1, chunk_size=16, force=True,
    )
    original = open_split("profiles", "validation")
    repeat = PoolSplit(rebuilt, "profiles", "validation")
    assert [original[i]["source_id"] for i in range(len(original))] == [
        repeat[i]["source_id"] for i in range(len(repeat))
    ]


def test_a_validation_split_larger_than_the_subset_is_refused(pool_cache, tmp_path):
    with pytest.raises(ValueError, match="must be smaller"):
        build_pooled_profile_cache(
            cache_path=tmp_path / "oversized", source_root=pool_cache.source,
            subsets=("profiles",), validation_size=OURS_COUNT, workers=1, chunk_size=16,
            force=True,
        )


def test_build_refuses_a_source_that_dropped_a_serialized_field(tmp_path):
    source = tmp_path / "source"
    # pyarrow silently ignores requested columns a file does not have, and the
    # renderer then skips the field: without the footer check this builds a
    # cache whose tax_id/national_id counts are zero for every profile.
    write_pool_parquet(
        source, "profiles", [pool_row(index) for index in range(8)], omit=("tax_id", "national_id")
    )
    with pytest.raises(ValueError, match="missing serialized profile fields") as error:
        build_pooled_profile_cache(
            cache_path=tmp_path / "cache", source_root=source, subsets=("profiles",),
            validation_size=2, workers=1, chunk_size=4, force=True,
        )
    message = str(error.value)
    assert "tax_id" in message and "national_id" in message
    assert "dropped_columns" in message
    assert not (tmp_path / "cache" / "profiles").exists()


def test_resolve_profile_keys_reads_the_schema_off_a_concat_dataset(open_split):
    both = ConcatDataset([open_split("profiles", "train"),
                          open_split("mockaroo_profiles", "train")])
    assert resolve_profile_keys(both) == TEN_M_PROFILE_KEYS
    assert resolve_profile_keys(Subset(Subset(both, [0, 1]), [1])) == TEN_M_PROFILE_KEYS
    # Nothing schema-aware in the tree means the Privasis vocabulary.
    assert resolve_profile_keys(SimpleNamespace()) == tuple(PROFILE_KEYS)


def test_resolve_profile_keys_rejects_disagreeing_datasets(open_split):
    # Shaped like a ConcatDataset without needing a real one: the resolver
    # walks `.datasets`, so a pool cache beside a Privasis-schema dataset is
    # exactly the mix that must be refused rather than silently mislabeled.
    mixed = SimpleNamespace(
        datasets=[open_split("profiles", "train"), SimpleNamespace(profile_keys=PROFILE_KEYS)]
    )
    with pytest.raises(ValueError, match="disagree"):
        resolve_profile_keys(mixed)
    with pytest.raises(ValueError, match="disagree"):
        resolve_profile_keys(Subset(mixed, [0]))


def test_manifest_records_a_content_hash_for_every_source_shard(subset_manifest):
    shards = subset_manifest("profiles")["source"]["shards"]
    assert shards
    for entry in shards:
        # sha256, not mtime: scp/rsync does not preserve timestamps.
        assert len(entry["sha256"]) == 64
        assert entry["size"] > 0


def test_manifest_records_which_fields_the_source_actually_filled(
        pool_cache, open_split, subset_manifest):
    subset_fill = subset_manifest("mockaroo_profiles")["field_fill"]
    assert set(subset_fill) == set(TEN_M_PROFILE_KEYS)
    # The fixture nulls state and national_id in every mockaroo row.
    assert subset_fill["state"] == 0
    assert subset_fill["national_id"] == 0
    assert subset_fill["region"] == MOCKAROO_COUNT
    assert pool_cache.manifest["subsets"]["profiles"]["field_fill"]["state"] == OURS_COUNT

    dataset = open_split("mockaroo_profiles", "train")
    assert dataset.field_fill["national_id"] == 0
    assert dataset.field_fill["email"] == MOCKAROO_COUNT


def test_manifest_records_the_row_normalizer_per_subset(pool_cache, subset_manifest):
    subsets = pool_cache.manifest["subsets"]
    for subset in ("profiles", "mockaroo_profiles"):
        expected = render_row_normalizer(subset)[0]
        assert CITY_RESAMPLE_NORMALIZER in expected
        assert subsets[subset]["row_normalizer"] == expected
    assert subset_manifest("profiles")["row_normalizer"] == render_row_normalizer("profiles")[0]


@pytest.mark.parametrize("subset", ["profiles", "mockaroo_profiles"])
def test_verify_pool_sources_accepts_untouched_sources(pool_cache, subset):
    assert verify_pool_sources(pool_cache.root / subset) == []


def test_verify_pool_sources_reports_edited_and_missing_shards(pool_cache, tmp_path):
    copied = _copy_subset(pool_cache, tmp_path, "copy")

    def damage(manifest):
        shards = manifest["source"]["shards"]
        # Same size, different bytes: only the hash can catch this.
        shards[0]["sha256"] = "0" * 64
        # A shard that no longer exists must be reported, not crash.
        shards[1]["path"] = str(tmp_path / "gone.parquet")

    _rewrite_manifest(copied, damage)
    problems = verify_pool_sources(copied)
    assert len(problems) == 2
    assert any("content changed" in p for p in problems)
    assert any("gone.parquet" in p for p in problems)


def test_verify_pool_sources_flags_a_source_that_dropped_a_field(pool_cache, tmp_path):
    copied = _copy_subset(pool_cache, tmp_path, "dropped")
    rewritten = tmp_path / "rewritten"
    write_pool_parquet(
        rewritten, "profiles", [pool_row(index) for index in range(OURS_COUNT)],
        omit=("national_id",)
    )
    shards = sorted((rewritten / "profiles" / "parquet").glob("*.parquet"))

    def repoint(manifest):
        for entry, path in zip(manifest["source"]["shards"], shards, strict=True):
            entry["path"] = str(path)

    _rewrite_manifest(copied, repoint)
    problems = verify_pool_sources(copied)
    dropped = [p for p in problems if "no longer" in p]
    # One line for the whole set of shards, not one per shard.
    assert len(dropped) == 1
    assert "national_id" in dropped[0]
    assert f"{len(shards)} of {len(shards)} source shards" in dropped[0]


def test_verify_pool_sources_flags_a_manifest_without_hashes(pool_cache, tmp_path):
    copied = _copy_subset(pool_cache, tmp_path, "legacy")

    def strip_hashes(manifest):
        for entry in manifest["source"]["shards"]:
            entry.pop("sha256")

    _rewrite_manifest(copied, strip_hashes)
    problems = verify_pool_sources(copied)
    assert problems and all("without a content hash" in p for p in problems)


def test_a_cached_profile_states_the_whole_address_its_row_carries(open_split, qwen_tokenizer):
    ours_split = open_split("profiles", "train")
    ours = _decoded_field_values(ours_split, qwen_tokenizer, "address")
    postcodes = _decoded_field_values(ours_split, qwen_tokenizer, "postcode")
    assert ours
    for source_id, value in ours.items():
        index = int(source_id.split("_")[1])
        # The restated `postcode, city, country` stays: the template build cuts
        # the parts it wants, and a profile is never reshaped for it. What it
        # restates is the rendered postcode, which the render chain rewrites
        # with letters in for a quarter of the rows -- both move together.
        assert value.startswith(f"street{index}, {index}, {postcodes[source_id]}, ")
        assert value.endswith(f"country{index}")
    mockaroo = _decoded_field_values(open_split("mockaroo_profiles", "train"),
                                     qwen_tokenizer, "address")
    assert mockaroo
    for source_id, value in mockaroo.items():
        index = int(source_id.split("_")[1])
        assert value == f"{index} Mockaroo Street"


def test_a_cached_profile_is_the_prefix_the_template_build_renders(open_split, qwen_tokenizer):
    """A cached row is the string a document was conditioned on, token for token.

    The template build renders a drawn profile through
    `synthesis.render_row_normalizer`; the cache renders it through the same
    chain, so sampling a pool row at inference states its IP and its postcode
    in the forms training wrote, not the source's IPv4 and digits.
    """
    normalize = render_row_normalizer("profiles")[1]
    rendered = {}
    for index in range(OURS_COUNT):
        row = pool_row(index)
        rendered[row["profile_id"]] = render_profile(normalize(row), TEN_M_PROFILE_KEYS)[0]
    dataset = open_split("profiles", "train")
    assert len(dataset)
    for index in range(len(dataset)):
        row = dataset[index]
        decoded = qwen_tokenizer.decode(row["input_ids"], skip_special_tokens=True)
        assert decoded == rendered[row["source_id"]]


SUBSETS = ("profiles", "mockaroo_profiles")
SPLIT_OPTIONS = dict(validation_size=4, split_seed=1,
                     record_counts={subset: 10 for subset in SUBSETS})


def test_a_paired_cache_that_is_not_on_disk_is_refused_rather_than_skipped(tmp_path):
    """A named cache that is missing used to disable the split check silently."""
    missing = tmp_path / "pool_cache"
    for check in (
        lambda: require_profile_cache(missing, SUBSETS),
        lambda: profile_cache_manifests(missing, SUBSETS, **SPLIT_OPTIONS),
    ):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            check()


def test_a_build_that_says_it_is_paired_with_no_cache_passes_and_records_none():
    require_profile_cache(None, SUBSETS)
    assert profile_cache_manifests(None, SUBSETS, **SPLIT_OPTIONS) == {}


@pytest.fixture
def paired_cache(tmp_path):
    """A paired cache directory whose subsets split ten records as the options say."""
    for subset in SUBSETS:
        (tmp_path / subset).mkdir(parents=True)
        (tmp_path / subset / "manifest.json").write_text(json.dumps(
            {"validation_size": 4, "split_seed": 1, "source": {"record_count": 10}}
        ))
    return tmp_path


def test_a_paired_cache_that_splits_the_pool_the_same_way_is_recorded(paired_cache):
    require_profile_cache(paired_cache, SUBSETS)
    assert set(profile_cache_manifests(paired_cache, SUBSETS, **SPLIT_OPTIONS)) == set(SUBSETS)


def test_a_paired_cache_that_splits_the_pool_differently_is_refused(paired_cache):
    with pytest.raises(ValueError, match="would not share"):
        profile_cache_manifests(paired_cache, SUBSETS, **{**SPLIT_OPTIONS, "validation_size": 5})
