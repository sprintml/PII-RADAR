"""Cache, serialization, and reporting for the 10.67M scronion profile pool."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
    ProfileSchema,
    resolve_profile_keys,
)
from src.edit_regen.data.profiles.pool import (
    CachedPooledProfileDataset,
    build_pooled_profile_cache,
    verify_pool_sources,
)
from src.edit_regen.data.profiles.serialization import (
    annotate_offsets,
    render_profile,
)
from src.edit_regen.trainer.reporting import ProfileReportBatch, ProfileReportingStrategy


def _row(index: int, **overrides):
    """One pool row; every field stated unless explicitly overridden."""
    row = {"profile_id": f"row_{index:05d}", "source": "ours"}
    for field in TEN_M_PROFILE_KEYS:
        row[field] = f"{field}{index}"
    row.update(overrides)
    return row


def _write_parquet(directory, subset, rows):
    target = directory / subset / "parquet"
    target.mkdir(parents=True)
    columns = ["profile_id", "source", *TEN_M_PROFILE_KEYS]
    # Keep None as a real null: the pool's parquet is null, not the text "None".
    table = pa.table(
        {
            name: [None if row[name] is None else str(row[name]) for row in rows]
            for name in columns
        },
        schema=pa.schema([pa.field(name, pa.string()) for name in columns]),
    )
    # Two shards, so the builder's shard-then-row ordering is exercised.
    half = max(1, len(rows) // 2)
    pq.write_table(table.slice(0, half), target / "part-00000-of-00002.parquet")
    pq.write_table(table.slice(half), target / "part-00001-of-00002.parquet")


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------


def test_schema_rejects_a_vocabulary_too_wide_for_int8_field_ids():
    with pytest.raises(ValueError, match="int8"):
        ProfileSchema("too-wide", tuple(f"f{index}" for index in range(128)))
    with pytest.raises(ValueError, match="duplicate"):
        ProfileSchema("dupes", ("email", "email"))


def test_render_profile_emits_key_value_pairs_in_schema_order():
    text, spans = render_profile(
        {"email": "a@b.c", "region": "BR", "sex": "female"},
        TEN_M_PROFILE_KEYS,
    )
    # Schema order, not mapping order: region(0) precedes sex(1) precedes email(5).
    assert text == "region: BR; sex: female; email: a@b.c"
    assert [(role, field_id) for _, _, role, field_id in spans] == [
        (PROFILE_TOKEN_ROLE_KEY, 0),
        (PROFILE_TOKEN_ROLE_VALUE, 0),
        (PROFILE_TOKEN_ROLE_KEY, 1),
        (PROFILE_TOKEN_ROLE_VALUE, 1),
        (PROFILE_TOKEN_ROLE_KEY, 5),
        (PROFILE_TOKEN_ROLE_VALUE, 5),
    ]
    for start, stop, role, field_id in spans:
        expected = (
            TEN_M_PROFILE_KEYS[field_id]
            if role == PROFILE_TOKEN_ROLE_KEY
            else {"region": "BR", "sex": "female", "email": "a@b.c"}[
                TEN_M_PROFILE_KEYS[field_id]
            ]
        )
        assert text[start:stop] == expected


def test_render_profile_skips_absent_and_empty_fields():
    text, _ = render_profile(
        {"region": "BR", "state": None, "postcode": "", "sex": "male"},
        TEN_M_PROFILE_KEYS,
    )
    assert text == "region: BR; sex: male"
    with pytest.raises(ValueError, match="no non-empty allowed fields"):
        render_profile({"profile_id": "x", "source": "ours"}, TEN_M_PROFILE_KEYS)


def test_render_profile_never_serializes_profile_id_or_source():
    text, _ = render_profile(_row(7), TEN_M_PROFILE_KEYS)
    assert "row_00007" not in text
    assert "source" not in text


def test_annotate_offsets_rejects_a_token_spanning_two_fields():
    text, spans = render_profile({"region": "BR", "sex": "male"}, TEN_M_PROFILE_KEYS)
    # One "token" deliberately covering the whole string touches both fields.
    with pytest.raises(ValueError, match="spanning multiple profile fields"):
        annotate_offsets([(0, len(text))], spans, source_index="row_0")


# --------------------------------------------------------------------------
# Cache build and readback
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pool_cache(tmp_path_factory):
    source = tmp_path_factory.mktemp("pool_source")
    _write_parquet(source, "profiles", [_row(index) for index in range(64)])
    _write_parquet(
        source,
        "mockaroo_profiles",
        # Mockaroo rows are structurally sparse; nulls must survive the round trip.
        [_row(index, state=None, iban=None, source="mockaroo") for index in range(32)],
    )
    destination = tmp_path_factory.mktemp("pool_cache") / "cache"
    manifest = build_pooled_profile_cache(
        cache_path=destination,
        source_root=source,
        validation_size=8,
        split_seed=123,
        workers=1,
        chunk_size=16,
        force=True,
    )
    return SimpleNamespace(root=destination, manifest=manifest, source=source)


def _open(cache, subset, split):
    return CachedPooledProfileDataset(
        args=None, cache_path=cache.root / subset, split=split
    )


def test_cache_manifest_records_the_pool_schema(pool_cache):
    manifest = pool_cache.manifest
    assert manifest["profile_schema"] == "10m-profiles-v1"
    assert manifest["profile_keys"] == list(TEN_M_PROFILE_KEYS)
    assert len(manifest["profile_keys"]) == 27
    assert set(manifest["subsets"]) == {"profiles", "mockaroo_profiles"}


@pytest.mark.parametrize(
    ("subset", "total"), [("profiles", 64), ("mockaroo_profiles", 32)]
)
def test_splits_are_disjoint_and_exhaustive(pool_cache, subset, total):
    train = _open(pool_cache, subset, "train")
    validation = _open(pool_cache, subset, "validation")
    assert len(validation) == 8
    assert len(train) == total - 8

    train_ids = {train[index]["source_id"] for index in range(len(train))}
    validation_ids = {
        validation[index]["source_id"] for index in range(len(validation))
    }
    assert not train_ids & validation_ids
    assert len(train_ids | validation_ids) == total


def test_rows_are_internally_aligned_and_annotated(pool_cache):
    dataset = _open(pool_cache, "profiles", "train")
    assert dataset.profile_keys == TEN_M_PROFILE_KEYS
    for index in range(len(dataset)):
        row = dataset[index]
        length = len(row["input_ids"])
        assert length == len(row["profile_token_roles"]) == len(row["profile_field_ids"])
        assert length == dataset.sequence_lengths[index]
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
        assert len(row["encoder_input_ids"]) == len(row["encoder_attention_mask"])


def test_sparse_mockaroo_rows_omit_their_null_fields(pool_cache):
    dataset = _open(pool_cache, "mockaroo_profiles", "train")
    absent = {
        TEN_M_PROFILE_KEYS.index("state"),
        TEN_M_PROFILE_KEYS.index("iban"),
    }
    present = {
        field_id
        for index in range(len(dataset))
        for field_id in dataset[index]["profile_field_ids"]
    }
    assert not (present & absent)
    assert TEN_M_PROFILE_KEYS.index("region") in present


def test_the_split_is_reproducible_from_the_seed(pool_cache, tmp_path):
    rebuilt = tmp_path / "again"
    build_pooled_profile_cache(
        cache_path=rebuilt,
        source_root=pool_cache.source,
        subsets=("profiles",),
        validation_size=8,
        split_seed=123,
        workers=1,
        chunk_size=16,
        force=True,
    )
    original = _open(pool_cache, "profiles", "validation")
    repeat = CachedPooledProfileDataset(
        args=None, cache_path=rebuilt / "profiles", split="validation"
    )
    assert [original[i]["source_id"] for i in range(len(original))] == [
        repeat[i]["source_id"] for i in range(len(repeat))
    ]


def test_a_validation_split_larger_than_the_subset_is_refused(pool_cache, tmp_path):
    with pytest.raises(ValueError, match="must be smaller"):
        build_pooled_profile_cache(
            cache_path=tmp_path / "oversized",
            source_root=pool_cache.source,
            subsets=("profiles",),
            validation_size=64,
            workers=1,
            chunk_size=16,
            force=True,
        )


def test_resolve_profile_keys_reads_the_schema_off_a_concat_dataset(pool_cache):
    from torch.utils.data import ConcatDataset, Subset

    both = ConcatDataset(
        [
            _open(pool_cache, "profiles", "train"),
            _open(pool_cache, "mockaroo_profiles", "train"),
        ]
    )
    assert resolve_profile_keys(both) == TEN_M_PROFILE_KEYS
    assert resolve_profile_keys(Subset(Subset(both, [0, 1]), [1])) == TEN_M_PROFILE_KEYS
    # Nothing schema-aware in the tree means the Privasis vocabulary.
    assert resolve_profile_keys(SimpleNamespace()) == tuple(PROFILE_KEYS)


def test_resolve_profile_keys_rejects_disagreeing_datasets(pool_cache):
    # Shaped like a ConcatDataset without needing a real one: the resolver
    # walks `.datasets`, so a pool cache beside a Privasis-schema dataset is
    # exactly the mix that must be refused rather than silently mislabelled.
    mixed = SimpleNamespace(
        datasets=[
            _open(pool_cache, "profiles", "train"),
            SimpleNamespace(profile_keys=PROFILE_KEYS),
        ]
    )
    with pytest.raises(ValueError, match="disagree"):
        resolve_profile_keys(mixed)
    with pytest.raises(ValueError, match="disagree"):
        resolve_profile_keys(torch.utils.data.Subset(mixed, [0]))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _trainer():
    accelerator = SimpleNamespace(reduce=lambda counts, reduction="sum": counts)
    return SimpleNamespace(
        args=SimpleNamespace(
            report_to=("wandb",),
            logging_first_step=False,
            prediction_logging_steps=None,
        ),
        state=SimpleNamespace(global_step=1, logging_steps=2),
        accelerator=accelerator,
    )


def test_per_field_metrics_are_named_by_the_configured_schema():
    strategy = ProfileReportingStrategy(field_names=TEN_M_PROFILE_KEYS)
    trainer = _trainer()
    model = SimpleNamespace(training=True)

    # "region: BR" then "sex: male" as four supervised tokens; field 26
    # (mac_address) exercises an id the Privasis vocabulary cannot represent.
    labels = torch.tensor([[10, 11, 12, 13]])
    roles = torch.tensor(
        [[PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE] * 2]
    )
    field_ids = torch.tensor([[0, 0, 26, 26]])
    logits = torch.full((1, 5, 32), -10.0)
    # Predict the first value token correctly and the second one wrongly.
    for position, token in enumerate([10, 11, 12, 31]):
        logits[0, position, token] = 10.0

    strategy.capture(
        trainer=trainer,
        model=model,
        batch=ProfileReportBatch(
            outputs={"loss": torch.tensor(0.0), "logits": logits},
            labels=labels,
            profile_token_roles=roles,
            profile_field_ids=field_ids,
            attention_mask=torch.ones_like(labels),
        ),
    )
    logs = {"loss": 1.0}
    strategy.flush(trainer=trainer, logs=logs)

    assert logs["profile_value_token_accuracy/region"] == pytest.approx(1.0)
    assert logs["profile_value_token_accuracy/mac_address"] == pytest.approx(0.0)
    # Privasis field names must not leak into a pool run's metrics.
    assert not any(key.endswith("/blood_type") for key in logs)


def test_reporting_rejects_a_field_id_outside_the_configured_schema():
    strategy = ProfileReportingStrategy(field_names=PROFILE_KEYS)
    labels = torch.tensor([[10, 11]])
    logits = torch.full((1, 3, 32), -10.0)
    with pytest.raises(ValueError, match="unknown field ID"):
        strategy.capture(
            trainer=_trainer(),
            model=SimpleNamespace(training=True),
            batch=ProfileReportBatch(
                outputs={"loss": torch.tensor(0.0), "logits": logits},
                labels=labels,
                profile_token_roles=torch.tensor(
                    [[PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE]]
                ),
                # 26 is valid for the pool schema but not for Privasis' twenty.
                profile_field_ids=torch.tensor([[26, 26]]),
                attention_mask=torch.ones_like(labels),
            ),
        )


# --------------------------------------------------------------------------
# Source provenance
# --------------------------------------------------------------------------


def test_manifest_records_a_content_hash_for_every_source_shard(pool_cache):
    shards = json.loads(
        (pool_cache.root / "profiles" / "manifest.json").read_text()
    )["source"]["shards"]
    assert shards
    for entry in shards:
        # sha256, not mtime: scp/rsync does not preserve timestamps.
        assert len(entry["sha256"]) == 64
        assert entry["size"] > 0


def test_verify_pool_sources_accepts_untouched_sources(pool_cache):
    assert verify_pool_sources(pool_cache.root / "profiles") == []
    assert verify_pool_sources(pool_cache.root / "mockaroo_profiles") == []


def test_verify_pool_sources_reports_edited_and_missing_shards(pool_cache, tmp_path):
    import shutil

    copied = tmp_path / "copy"
    shutil.copytree(pool_cache.root / "profiles", copied)
    manifest = json.loads((copied / "manifest.json").read_text())
    shards = manifest["source"]["shards"]

    # Same size, different bytes: only the hash can catch this.
    shards[0]["sha256"] = "0" * 64
    # A shard that no longer exists must be reported, not crash.
    shards[1]["path"] = str(tmp_path / "gone.parquet")
    (copied / "manifest.json").write_text(json.dumps(manifest))

    problems = verify_pool_sources(copied)
    assert len(problems) == 2
    assert any("content changed" in p for p in problems)
    assert any("gone.parquet" in p for p in problems)


def test_verify_pool_sources_flags_a_manifest_without_hashes(pool_cache, tmp_path):
    import shutil

    copied = tmp_path / "legacy"
    shutil.copytree(pool_cache.root / "profiles", copied)
    manifest = json.loads((copied / "manifest.json").read_text())
    for entry in manifest["source"]["shards"]:
        entry.pop("sha256")
    (copied / "manifest.json").write_text(json.dumps(manifest))

    problems = verify_pool_sources(copied)
    assert problems and all("without a content hash" in p for p in problems)
