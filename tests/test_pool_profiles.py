"""Cache, serialization, and reporting for the 10.67M scronion profile pool."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import AutoTokenizer

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_SERIALIZATION,
    PROFILE_SERIALIZATION_COMPACT,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
    ProfileSchema,
    grammar_for_keys,
    profile_grammar,
    resolve_profile_keys,
)
from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
from src.edit_regen.data.profiles.pool import (
    CITY_RESAMPLE_NORMALIZER,
    CachedPooledProfileDataset,
    UnparseableAddress,
    address_body,
    build_pooled_profile_cache,
    parse_address,
    profile_cache_manifests,
    require_profile_cache,
    split_address,
    street_line,
    verify_pool_sources,
)
from src.edit_regen.data.profiles.synthesis import gazetteer_path

# Every subset's rows now go through `resample_profile_city`, which reads the
# pinned GeoNames snapshot; it lives under the gitignored data/ tree.
needs_gazetteer = pytest.mark.skipif(
    not gazetteer_path().is_file(),
    reason=f"the pinned GeoNames snapshot is not at {gazetteer_path()}",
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
    # `ours` addresses follow the source template, which the build prunes to
    # its first two parts; Mockaroo rows override this with a bare street.
    row["address"] = (
        f"street{index}, {index}, postcode{index}, city{index}, country{index}"
    )
    row.update(overrides)
    return row


def _write_parquet(directory, subset, rows, omit=()):
    """Write one subset's shards; ``omit`` drops columns from the schema.

    A dropped column is how an upstream view that stopped exporting a field
    looks on disk -- distinct from a column that is present but null.
    """
    target = directory / subset / "parquet"
    target.mkdir(parents=True)
    columns = [
        name
        for name in ["profile_id", "source", *TEN_M_PROFILE_KEYS]
        if name not in set(omit)
    ]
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
    # Schema order, not mapping order: region(0) precedes sex(1) precedes email(4).
    # The 10M schema renders the compact grammar: no space after the colon.
    assert text == "region:BR; sex:female; email:a@b.c"
    assert [(role, field_id) for _, _, role, field_id in spans] == [
        (PROFILE_TOKEN_ROLE_KEY, 0),
        (PROFILE_TOKEN_ROLE_VALUE, 0),
        (PROFILE_TOKEN_ROLE_KEY, 1),
        (PROFILE_TOKEN_ROLE_VALUE, 1),
        (PROFILE_TOKEN_ROLE_KEY, 4),
        (PROFILE_TOKEN_ROLE_VALUE, 4),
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
    assert text == "region:BR; sex:male"
    with pytest.raises(ValueError, match="no non-empty allowed fields"):
        render_profile({"profile_id": "x", "source": "ours"}, TEN_M_PROFILE_KEYS)


def test_render_profile_never_serializes_profile_id_or_source():
    text, _ = render_profile(_row(7), TEN_M_PROFILE_KEYS)
    assert "row_00007" not in text
    assert "source" not in text


def test_each_schema_renders_its_own_grammar():
    """The pool dropped the space after the colon; Privasis keeps it."""
    compact = profile_grammar(PROFILE_SERIALIZATION_COMPACT)
    spaced = profile_grammar(PROFILE_SERIALIZATION)
    assert (compact.pair, compact.field) == (":", "; ")
    # The field separator keeps its space: `"; "` appears in no pool value,
    # while a bare `";"` does, so it is what stays unambiguous to split on.
    assert (spaced.pair, spaced.field) == (": ", "; ")
    assert grammar_for_keys(TEN_M_PROFILE_KEYS) is compact
    assert grammar_for_keys(PROFILE_KEYS) is spaced
    # An ad-hoc vocabulary is not a registered schema and keeps the original.
    assert grammar_for_keys(("email", "age")) is spaced

    values = {"region": "BR", "sex": "female"}
    pool_text, _ = render_profile(values, TEN_M_PROFILE_KEYS)
    assert pool_text == "region:BR; sex:female"
    privasis_text, _ = render_profile({"age": "32", "sex": "female"}, PROFILE_KEYS)
    assert privasis_text == "age: 32; sex: female"
    # An explicit grammar overrides the vocabulary's default.
    override, _ = render_profile(values, TEN_M_PROFILE_KEYS, grammar=spaced)
    assert override == "region: BR; sex: female"


def test_render_refuses_a_value_holding_the_field_separator():
    # A value containing "; " would render text that cannot be split back into
    # the fields it came from, so it is refused rather than silently cached.
    with pytest.raises(ValueError, match="field separator"):
        render_profile({"city": "Bonn; Bad Godesberg"}, TEN_M_PROFILE_KEYS)
    # A colon inside a value is fine: a segment splits at its first one.
    text, spans = render_profile(
        {"region": "DE", "phone_number": "+49:30:1234567"}, TEN_M_PROFILE_KEYS
    )
    assert text == "region:DE; phone_number:+49:30:1234567"
    start, stop, role, field_id = spans[-1]
    assert text[start:stop] == "+49:30:1234567"
    assert role == PROFILE_TOKEN_ROLE_VALUE


def test_generated_text_is_parsed_under_the_schema_grammar():
    from src.edit_regen.evaluation.generation import parse_profile_text

    text, _ = render_profile(
        {"region": "DE", "phone_number": "+49:30:1234567"}, TEN_M_PROFILE_KEYS
    )
    parsed = parse_profile_text(
        text, profile_keys=TEN_M_PROFILE_KEYS, eos_present=True, eos_terminal=True
    )
    assert parsed.entries == (("region", "DE"), ("phone_number", "+49:30:1234567"))
    assert parsed.text_round_trip and parsed.parse_valid
    # Text in the old spaced form still splits, but the space it no longer
    # owns lands inside every value, so the parsed values are wrong even
    # though the text itself round trips. Per-field metrics, not the round
    # trip flag, are what a stale generation shows up in.
    stale = parse_profile_text(
        "region: DE; phone_number: +49:30:1234567",
        profile_keys=TEN_M_PROFILE_KEYS,
        eos_present=True,
        eos_terminal=True,
    )
    assert stale.entries == (
        ("region", " DE"),
        ("phone_number", " +49:30:1234567"),
    )
    assert stale.text_round_trip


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
    if not gazetteer_path().is_file():
        pytest.skip(f"the pinned GeoNames snapshot is not at {gazetteer_path()}")
    source = tmp_path_factory.mktemp("pool_source")
    _write_parquet(source, "profiles", [_row(index) for index in range(64)])
    _write_parquet(
        source,
        "mockaroo_profiles",
        # Mockaroo rows are structurally sparse; nulls must survive the round trip.
        [
            _row(
                index,
                state=None,
                national_id=None,
                source="mockaroo",
                address=f"{index} Mockaroo Street",
            )
            for index in range(32)
        ],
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
    assert manifest["profile_schema"] == "10m-profiles-v2"
    assert manifest["profile_keys"] == list(TEN_M_PROFILE_KEYS)
    assert len(manifest["profile_keys"]) == 21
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
        TEN_M_PROFILE_KEYS.index("national_id"),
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

    # "region: BR" then "sex: male" as four supervised tokens; field 20
    # (ip_address) exercises an id the Privasis vocabulary cannot represent.
    labels = torch.tensor([[10, 11, 12, 13]])
    roles = torch.tensor(
        [[PROFILE_TOKEN_ROLE_KEY, PROFILE_TOKEN_ROLE_VALUE] * 2]
    )
    field_ids = torch.tensor([[0, 0, 20, 20]])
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
    assert logs["profile_value_token_accuracy/ip_address"] == pytest.approx(0.0)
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
                # 20 is valid for the pool schema but not for Privasis' twenty.
                profile_field_ids=torch.tensor([[20, 20]]),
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


def test_build_refuses_a_source_that_dropped_a_serialized_field(tmp_path):
    source = tmp_path / "source"
    # pyarrow silently ignores requested columns a file does not have, and the
    # renderer then skips the field: without the footer check this builds a
    # cache whose tax_id/national_id counts are zero for every profile.
    _write_parquet(
        source, "profiles", [_row(index) for index in range(8)], omit=("tax_id", "national_id")
    )
    with pytest.raises(ValueError, match="missing serialized profile fields") as error:
        build_pooled_profile_cache(
            cache_path=tmp_path / "cache",
            source_root=source,
            subsets=("profiles",),
            validation_size=2,
            workers=1,
            chunk_size=4,
            force=True,
        )
    message = str(error.value)
    assert "tax_id" in message and "national_id" in message
    assert "dropped_columns" in message
    assert not (tmp_path / "cache" / "profiles").exists()


def test_manifest_records_which_fields_the_source_actually_filled(pool_cache):
    subset_fill = json.loads(
        (pool_cache.root / "mockaroo_profiles" / "manifest.json").read_text()
    )["field_fill"]
    assert set(subset_fill) == set(TEN_M_PROFILE_KEYS)
    # The fixture nulls state and national_id in every mockaroo row.
    assert subset_fill["state"] == 0
    assert subset_fill["national_id"] == 0
    assert subset_fill["region"] == 32
    assert pool_cache.manifest["subsets"]["profiles"]["field_fill"]["state"] == 64

    dataset = _open(pool_cache, "mockaroo_profiles", "train")
    assert dataset.field_fill["national_id"] == 0
    assert dataset.field_fill["email"] == 32


def test_verify_pool_sources_flags_a_source_that_dropped_a_field(
    pool_cache, tmp_path
):
    import shutil

    copied = tmp_path / "dropped"
    shutil.copytree(pool_cache.root / "profiles", copied)
    rewritten = tmp_path / "rewritten"
    _write_parquet(
        rewritten, "profiles", [_row(index) for index in range(64)], omit=("national_id",)
    )
    manifest = json.loads((copied / "manifest.json").read_text())
    shards = sorted((rewritten / "profiles" / "parquet").glob("*.parquet"))
    for entry, path in zip(manifest["source"]["shards"], shards, strict=True):
        entry["path"] = str(path)
    (copied / "manifest.json").write_text(json.dumps(manifest))

    problems = verify_pool_sources(copied)
    dropped = [p for p in problems if "no longer" in p]
    # One line for the whole set of shards, not one per shard.
    assert len(dropped) == 1
    assert "national_id" in dropped[0]
    assert f"{len(shards)} of {len(shards)} source shards" in dropped[0]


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


# --------------------------------------------------------------------------
# Reading an address without reshaping it
# --------------------------------------------------------------------------


def test_address_body_drops_the_parts_the_row_restates():
    row = _row(
        3,
        address="Largo Martins, 112, 59800-000, Martins, Brazil",
        postcode="59800-000",
        city="Martins",
        country="Brazil",
    )
    assert address_body(row) == "Largo Martins, 112"
    # Reading is not rewriting: the row keeps the whole address it states.
    assert row["address"] == "Largo Martins, 112, 59800-000, Martins, Brazil"


def test_address_body_matches_fields_not_commas():
    # The Dutch country name carries a comma, so a positional split would
    # keep the wrong parts.
    row = _row(
        4,
        address="Bavel Plein, 167, 4854 AB, Bavel, Netherlands, Kingdom Of The",
        postcode="4854 AB",
        city="Bavel",
        country="Netherlands, Kingdom Of The",
    )
    assert address_body(row) == "Bavel Plein, 167"


def test_address_body_passes_through_an_address_without_the_suffix():
    # `number street`, which is what the mockaroo and generated rows write.
    assert address_body(_row(5, address="98 Norway Maple Trail")) == "98 Norway Maple Trail"
    # Nothing left after the suffix is not a body, so it is left alone and the
    # parser is the one that refuses it.
    row = _row(6, address=", postcode6, city6, country6")
    assert address_body(row) == row["address"]
    with pytest.raises(UnparseableAddress):
        parse_address(row)
    assert address_body(_row(7, address=None)) == ""


def test_a_digit_initial_street_is_cut_after_the_suffix_not_before():
    """`3 Maja, 115, ...` parses as street `3 Maja`, not building number `3`."""
    row = _row(
        8,
        address="3 Maja, 115, 00-001, Warszawa, Poland",
        postcode="00-001",
        city="Warszawa",
        country="Poland",
        region="PL",
    )
    assert split_address(row) == ("115", "3 Maja")
    assert street_line(row) == "3 Maja 115"


def _decoded_field_values(cache, subset, split, field):
    tokenizer = AutoTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION)
    field_id = TEN_M_PROFILE_KEYS.index(field)
    dataset = _open(cache, subset, split)
    values = {}
    for index in range(len(dataset)):
        row = dataset[index]
        ids = [
            token
            for token, role, fid in zip(
                row["input_ids"], row["profile_token_roles"], row["profile_field_ids"]
            )
            if role == PROFILE_TOKEN_ROLE_VALUE and fid == field_id
        ]
        # The value's first token carries the space after ": " in Qwen's vocabulary.
        values[row["source_id"]] = tokenizer.decode(ids).strip()
    return values


def test_a_cached_profile_states_the_whole_address_its_row_carries(pool_cache):
    ours = _decoded_field_values(pool_cache, "profiles", "train", "address")
    assert ours
    for source_id, value in ours.items():
        index = int(source_id.split("_")[1])
        # The restated `postcode, city, country` stays: the template build cuts
        # the parts it wants, and a profile is never reshaped for it.
        assert value.startswith(f"street{index}, {index}, postcode{index}, ")
        assert value.endswith(f"country{index}")
    mockaroo = _decoded_field_values(pool_cache, "mockaroo_profiles", "train", "address")
    assert mockaroo
    for source_id, value in mockaroo.items():
        index = int(source_id.split("_")[1])
        assert value == f"{index} Mockaroo Street"


def test_manifest_records_the_row_normalizer_per_subset(pool_cache):
    subsets = pool_cache.manifest["subsets"]
    assert subsets["profiles"]["row_normalizer"] == CITY_RESAMPLE_NORMALIZER
    assert subsets["mockaroo_profiles"]["row_normalizer"] == CITY_RESAMPLE_NORMALIZER
    ours = json.loads((pool_cache.root / "profiles" / "manifest.json").read_text())
    assert ours["row_normalizer"] == CITY_RESAMPLE_NORMALIZER


def test_reader_refuses_a_cache_built_without_the_subsets_normalizer(
    pool_cache, tmp_path
):
    import shutil

    copy = tmp_path / "cache"
    shutil.copytree(pool_cache.root, copy)
    # Every subset now carries one, so a cache predating the city resample is
    # refused for each of them rather than only for `profiles`.
    for subset in ("profiles", "mockaroo_profiles"):
        manifest_path = copy / subset / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["row_normalizer"]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(RuntimeError, match="row_normalizer=None"):
            CachedPooledProfileDataset(args=None, cache_path=copy / subset, split="train")


# --------------------------------------------------------------------------
# Address parts
# --------------------------------------------------------------------------


def test_split_address_reads_every_subsets_own_format():
    """`street, number` for the pruned pool rows, `number street` for the rest."""
    assert split_address({"address": "Lübsstraße, 115"}) == ("115", "Lübsstraße")
    assert split_address({"address": "2977 International Junction"}) == \
        ("2977", "International Junction")
    # The anglophone rows put a secondary unit in front; it belongs to neither
    # part and only `street_line` puts it back.
    assert split_address({"address": "Flat 12B, 5 High St"}) == ("5", "High St")
    assert split_address({"address": "Apt. 4, 5 High St"}) == ("5", "High St")
    # A street that begins with a digit is not a building number: the comma
    # form is read first.
    assert split_address({"address": "3 Maja, 115"}) == ("115", "3 Maja")
    # Numbers as the sources write them.
    for number in ("12A", "12/14", "115-117"):
        assert split_address({"address": f"High St, {number}"}) == (number, "High St")


def test_an_address_that_will_not_cut_is_refused_rather_than_rendered_whole():
    for address in ("", None, "Hauptstrasse", "Flat 12B, High St", "Some Place, Leeds"):
        with pytest.raises(UnparseableAddress):
            split_address({"address": address})


def test_street_line_joins_the_parts_the_way_the_region_writes_them():
    parts = {"address": "Lübsstraße, 115"}
    assert street_line({**parts, "region": "DE"}) == "Lübsstraße 115"
    assert street_line({**parts, "region": "ES"}) == "Lübsstraße, 115"
    assert street_line({**parts, "region": "GB"}) == "115 Lübsstraße"
    # A region the table does not name keeps the order its own address was
    # written in, which is all the pool says about it.
    assert street_line({**parts, "region": "CN"}) == "Lübsstraße, 115"
    assert street_line({"address": "2977 International Junction", "region": "CN"}) == \
        "2977 International Junction"
    # The unit comes back in front, so a composed full_address still shows it.
    assert street_line({"address": "Flat 12B, 5 High St", "region": "GB"}) == \
        "Flat 12B, 5 High St"
    assert parse_address({"address": "Flat 12B, 5 High St"}).unit == "Flat 12B, "


def test_a_paired_cache_that_is_not_on_disk_is_refused_rather_than_skipped(tmp_path):
    """A named cache that is missing used to disable the split check silently."""
    subsets = ("profiles", "mockaroo_profiles")
    missing = tmp_path / "pool_cache"
    for check in (
        lambda: require_profile_cache(missing, subsets),
        lambda: profile_cache_manifests(missing, subsets, validation_size=4, split_seed=1,
                                        record_counts={subset: 10 for subset in subsets}),
    ):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            check()
    # A build that says it is paired with no cache still passes, and records none.
    require_profile_cache(None, subsets)
    assert profile_cache_manifests(None, subsets, validation_size=4, split_seed=1,
                                   record_counts={subset: 10 for subset in subsets}) == {}

    # A cache that is there, and splits the pool the same way, is recorded.
    for subset in subsets:
        (missing / subset).mkdir(parents=True)
        (missing / subset / "manifest.json").write_text(json.dumps(
            {"validation_size": 4, "split_seed": 1, "source": {"record_count": 10}}
        ))
    require_profile_cache(missing, subsets)
    recorded = profile_cache_manifests(missing, subsets, validation_size=4, split_seed=1,
                                       record_counts={subset: 10 for subset in subsets})
    assert set(recorded) == set(subsets)
    # ... and one that splits it differently is refused, as before.
    with pytest.raises(ValueError, match="would not share"):
        profile_cache_manifests(missing, subsets, validation_size=5, split_seed=1,
                                record_counts={subset: 10 for subset in subsets})
