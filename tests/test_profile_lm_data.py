"""The SmolLM profile-LM cache: shuffled key order, framing, and its contract."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.profiles.pool import POOL_CACHE_ALGORITHM

from src.edit_regen.config.arguments import SMOLLM_REPOSITORY, SMOLLM_REVISION
from src.edit_regen.data.contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_SERIALIZATION,
    PROFILE_SERIALIZATION_COMPACT,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
    TEN_M_PROFILE_KEYS,
)
from src.edit_regen.data.profiles.lm import (
    PROFILE_LM_PAD_TOKEN,
    KEY_ORDER_SCHEMA,
    KEY_ORDER_SHUFFLED,
    PROFILE_LM_CACHE_ALGORITHM,
    CachedProfileLMDataset,
    build_profile_lm_cache,
    field_permutation,
    load_profile_lm_tokenizer,
)
from src.edit_regen.evaluation.generation import parse_profile_text


def _row(index: int, **overrides):
    """One pool row; every field stated unless explicitly overridden."""
    row = {"profile_id": f"row_{index:05d}", "source": "ours"}
    for field in TEN_M_PROFILE_KEYS:
        row[field] = f"{field}{index}"
    row["address"] = (
        f"street{index}, {index}, postcode{index}, city{index}, country{index}"
    )
    row.update(overrides)
    return row


def _write_parquet(directory, subset, rows):
    target = directory / subset / "parquet"
    target.mkdir(parents=True)
    columns = ["profile_id", "source", *TEN_M_PROFILE_KEYS]
    table = pa.table(
        {
            name: [None if row[name] is None else str(row[name]) for row in rows]
            for name in columns
        },
        schema=pa.schema([pa.field(name, pa.string()) for name in columns]),
    )
    half = max(1, len(rows) // 2)
    pq.write_table(table.slice(0, half), target / "part-00000-of-00002.parquet")
    pq.write_table(table.slice(half), target / "part-00001-of-00002.parquet")


@pytest.fixture(scope="module")
def tokenizer():
    return load_profile_lm_tokenizer()


@pytest.fixture(scope="module")
def lm_cache(tmp_path_factory):
    source = tmp_path_factory.mktemp("profile_lm_source")
    _write_parquet(source, "profiles", [_row(index) for index in range(48)])
    _write_parquet(
        source,
        "mockaroo_profiles",
        [
            # Structurally sparse, the way the real subset is: an absent field
            # is skipped by the renderer rather than rendered empty.
            _row(
                index,
                postcode=None,
                state=None,
                source="mockaroo",
                address=f"{index} Mockaroo Street",
            )
            for index in range(32)
        ],
    )
    destination = tmp_path_factory.mktemp("profile_lm_cache") / "cache"
    manifest = build_profile_lm_cache(
        cache_path=destination,
        source_root=source,
        validation_size=8,
        split_seed=123,
        key_order_seed=4242,
        workers=1,
        chunk_size=16,
        force=True,
    )
    return SimpleNamespace(root=destination, manifest=manifest, source=source)


def _open(cache, subset, split, tokenizer=None):
    return CachedProfileLMDataset(
        args=None,
        cache_path=cache.root / subset,
        split=split,
        tokenizer=tokenizer,
    )


# --------------------------------------------------------------------------
# The permutation
# --------------------------------------------------------------------------


def test_the_permutation_is_reproducible_from_the_row_identity_alone():
    first = field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SHUFFLED,
        seed=4242,
        subset="profiles",
        source_index=7,
    )
    again = field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SHUFFLED,
        seed=4242,
        subset="profiles",
        source_index=7,
    )
    assert first == again
    assert sorted(first) == list(range(len(TEN_M_PROFILE_KEYS)))
    # Nothing about the draw may depend on anything but (seed, subset, row).
    assert first != field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SHUFFLED,
        seed=4242,
        subset="profiles",
        source_index=8,
    )
    assert first != field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SHUFFLED,
        seed=4243,
        subset="profiles",
        source_index=7,
    )
    assert first != field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SHUFFLED,
        seed=4242,
        subset="mockaroo_profiles",
        source_index=7,
    )


def test_schema_order_draws_no_permutation_at_all():
    assert field_permutation(
        TEN_M_PROFILE_KEYS,
        key_order=KEY_ORDER_SCHEMA,
        seed=4242,
        subset="profiles",
        source_index=7,
    ) == list(range(len(TEN_M_PROFILE_KEYS)))


def test_an_unknown_key_order_is_refused():
    with pytest.raises(ValueError, match="key_order"):
        field_permutation(
            TEN_M_PROFILE_KEYS,
            key_order="reversed",
            seed=1,
            subset="profiles",
            source_index=0,
        )


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def test_rows_are_bos_framed_and_eos_closed(lm_cache, tokenizer):
    dataset = _open(lm_cache, "profiles", "train", tokenizer)
    for index in range(len(dataset)):
        row = dataset[index]
        assert row["input_ids"][0] == tokenizer.bos_token_id
        assert row["input_ids"][-1] == tokenizer.eos_token_id
        assert row["attention_mask"] == [1] * len(row["input_ids"])
        assert row["profile_token_roles"][0] == PROFILE_TOKEN_ROLE_OTHER
        assert row["profile_token_roles"][-1] == PROFILE_TOKEN_ROLE_OTHER
        assert row["profile_field_ids"][0] == PROFILE_NO_FIELD_ID
        assert row["profile_field_ids"][-1] == PROFILE_NO_FIELD_ID
        assert len(row["input_ids"]) == len(row["profile_token_roles"])
        assert len(row["field_order"]) == len(TEN_M_PROFILE_KEYS)


def test_rows_render_the_compact_grammar_not_the_v1_fallback(lm_cache, tokenizer):
    """A permutation matches no registered schema, so the grammar is named.

    Left to `grammar_for_keys`, a permuted key tuple falls back to
    `plain-key-value-v1` and the whole corpus renders `key: value` instead of
    the pool's `key:value`.
    """
    dataset = _open(lm_cache, "profiles", "train", tokenizer)
    text = tokenizer.decode(dataset[0]["input_ids"][1:-1])
    assert "region:" in text and "region: " not in text
    assert "; " in text
    assert lm_cache.manifest["profile_serialization"] == PROFILE_SERIALIZATION_COMPACT
    assert PROFILE_SERIALIZATION not in lm_cache.manifest.values()


def test_every_row_draws_its_own_order_and_round_trips(lm_cache, tokenizer):
    dataset = _open(lm_cache, "profiles", "train", tokenizer)
    orders = set()
    for index in range(len(dataset)):
        row = dataset[index]
        orders.add(tuple(row["field_order"]))
        text = tokenizer.decode(row["input_ids"][1:-1])
        parsed = parse_profile_text(
            text, profile_keys=TEN_M_PROFILE_KEYS, eos_present=True, eos_terminal=True
        )
        # Valid in every way except the canonical order, which is the point.
        assert parsed.unordered_strict_generation_valid
        assert parsed.unordered_complete_schema
        assert not parsed.schema_valid
        emitted = [key for key, _ in parsed.entries]
        assert emitted == [TEN_M_PROFILE_KEYS[i] for i in row["field_order"]]
    assert len(orders) > len(dataset) // 2


def test_field_ids_are_canonical_not_positional(lm_cache, tokenizer):
    """Field ids index the schema, not where the field happened to land."""
    dataset = _open(lm_cache, "profiles", "train", tokenizer)
    row = dataset[0]
    assert row["field_order"] != list(range(len(TEN_M_PROFILE_KEYS)))
    keys_by_field: dict[int, list[int]] = {}
    for token, role, field_id in zip(
        row["input_ids"], row["profile_token_roles"], row["profile_field_ids"]
    ):
        if role == PROFILE_TOKEN_ROLE_KEY:
            keys_by_field.setdefault(field_id, []).append(token)
    for field_id, tokens in keys_by_field.items():
        assert tokenizer.decode(tokens).strip() == TEN_M_PROFILE_KEYS[field_id]


def test_absent_fields_are_skipped_rather_than_rendered_empty(lm_cache, tokenizer):
    dataset = _open(lm_cache, "mockaroo_profiles", "train", tokenizer)
    absent = {
        TEN_M_PROFILE_KEYS.index("postcode"),
        TEN_M_PROFILE_KEYS.index("state"),
    }
    for index in range(len(dataset)):
        row = dataset[index]
        stated = {
            field_id
            for field_id, role in zip(
                row["profile_field_ids"], row["profile_token_roles"]
            )
            if role == PROFILE_TOKEN_ROLE_VALUE
        }
        assert not (stated & absent)
        # The draw is still over the whole schema; only the rendering shrinks.
        assert sorted(row["field_order"]) == list(range(len(TEN_M_PROFILE_KEYS)))


def test_sequence_lengths_match_the_rows(lm_cache, tokenizer):
    dataset = _open(lm_cache, "profiles", "train", tokenizer)
    assert list(dataset.sequence_lengths) == [
        len(dataset[index]["input_ids"]) for index in range(len(dataset))
    ]


# --------------------------------------------------------------------------
# Splits and the manifest
# --------------------------------------------------------------------------


def test_splits_are_disjoint_and_exhaustive(lm_cache):
    train = _open(lm_cache, "profiles", "train")
    validation = _open(lm_cache, "profiles", "validation")
    train_ids = {train[i]["source_id"] for i in range(len(train))}
    validation_ids = {validation[i]["source_id"] for i in range(len(validation))}
    assert not (train_ids & validation_ids)
    assert len(train_ids | validation_ids) == 48
    assert len(validation_ids) == 8


def test_the_corpus_is_reproducible_from_its_seeds(lm_cache, tmp_path):
    rebuilt = tmp_path / "again"
    build_profile_lm_cache(
        cache_path=rebuilt,
        source_root=lm_cache.source,
        subsets=("profiles",),
        validation_size=8,
        split_seed=123,
        key_order_seed=4242,
        workers=1,
        chunk_size=16,
        force=True,
    )
    original = _open(lm_cache, "profiles", "validation")
    repeat = CachedProfileLMDataset(
        args=None, cache_path=rebuilt / "profiles", split="validation"
    )
    assert [original[i]["source_id"] for i in range(len(original))] == [
        repeat[i]["source_id"] for i in range(len(repeat))
    ]
    assert [original[i]["input_ids"] for i in range(len(original))] == [
        repeat[i]["input_ids"] for i in range(len(repeat))
    ]


def test_the_schema_order_ablation_renders_the_schema_order(lm_cache, tmp_path, tokenizer):
    ablation = tmp_path / "schema_order"
    build_profile_lm_cache(
        cache_path=ablation,
        source_root=lm_cache.source,
        subsets=("profiles",),
        validation_size=8,
        key_order=KEY_ORDER_SCHEMA,
        workers=1,
        chunk_size=16,
        force=True,
    )
    dataset = CachedProfileLMDataset(
        args=None, cache_path=ablation / "profiles", split="train"
    )
    assert dataset.key_order == KEY_ORDER_SCHEMA
    row = dataset[0]
    assert row["field_order"] == list(range(len(TEN_M_PROFILE_KEYS)))
    parsed = parse_profile_text(
        tokenizer.decode(row["input_ids"][1:-1]),
        profile_keys=TEN_M_PROFILE_KEYS,
        eos_present=True,
        eos_terminal=True,
    )
    assert parsed.ordered_keys and parsed.schema_valid


def test_the_manifest_records_the_policy_and_the_rebuild_line(lm_cache):
    manifest = lm_cache.manifest
    assert manifest["algorithm"] == PROFILE_LM_CACHE_ALGORITHM
    assert manifest["key_order"] == KEY_ORDER_SHUFFLED
    assert manifest["key_order_seed"] == 4242
    assert "one permutation" in manifest["key_order_policy"]
    assert manifest["lm_repository"] == SMOLLM_REPOSITORY
    assert manifest["lm_revision"] == SMOLLM_REVISION
    assert "BOS" in manifest["input_layout"]
    subset = json.loads(
        (lm_cache.root / "profiles" / "manifest.json").read_text(encoding="utf-8")
    )
    assert subset["field_fill"]["region"] == 48
    assert subset["tokens"]["total"] > 0
    assert subset["source"]["record_count"] == 48
    mockaroo = json.loads(
        (lm_cache.root / "mockaroo_profiles" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert mockaroo["field_fill"]["postcode"] == 0
    assert mockaroo["field_fill"]["region"] == 32


def test_a_cache_built_under_another_tokenizer_is_refused(lm_cache, tmp_path):
    """The rows are SmolLM ids, so a different tokenizer is a stale cache."""
    from transformers import AutoTokenizer

    other = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    with pytest.raises(RuntimeError, match="fingerprint"):
        CachedProfileLMDataset(
            args=None,
            cache_path=lm_cache.root / "profiles",
            split="train",
            tokenizer=other,
        )


def test_a_pool_cache_is_not_a_profile_lm_cache(lm_cache, tmp_path):
    """The two caches live under different algorithms and cannot swap."""
    stale = tmp_path / "stale"
    (stale).mkdir()
    (stale / "manifest.json").write_text(
        json.dumps({**lm_cache.manifest, "algorithm": POOL_CACHE_ALGORITHM}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="algorithm"):
        CachedProfileLMDataset(args=None, cache_path=stale, split="train")


# --------------------------------------------------------------------------
# Padding must not be EOS
# --------------------------------------------------------------------------


def test_padding_is_its_own_token_so_eos_stays_supervised(tokenizer):
    """SmolLM calls one token bos, eos, unk *and* pad; padding with it is fatal.

    `DataCollatorForLanguageModeling` masks labels by value, so padding with
    EOS sets every row's real EOS label to -100 and the model is never trained
    to stop -- it writes one profile and runs straight into the next. A run
    that did this scored `eos_valid` 0 and `unique_keys` 0 while its per-field
    diversity and format rates looked healthy.
    """
    import torch

    from src.edit_regen.data.collator import TextDocumentDataCollator

    assert tokenizer.pad_token == PROFILE_LM_PAD_TOKEN
    assert tokenizer.pad_token_id != tokenizer.eos_token_id
    assert tokenizer.padding_side == "right"

    batch = TextDocumentDataCollator(tokenizer)(
        [
            {"input_ids": [0, 100, 101, 102, 0], "attention_mask": [1] * 5},
            {"input_ids": [0, 200, 201, 0], "attention_mask": [1] * 4},
        ]
    )
    attended = batch["attention_mask"] == 1
    # Every attended token is a target, EOS included.
    assert torch.equal(batch["labels"][attended], batch["input_ids"][attended])
    # And only the padding is masked out.
    assert (batch["labels"][~attended] == -100).all()


def test_no_cached_row_renders_the_pad_token(lm_cache, tokenizer):
    """A rendered pad token would drop out of the loss as if it were padding."""
    pad = int(tokenizer.pad_token_id)
    for subset in ("profiles", "mockaroo_profiles"):
        for split in ("train", "validation"):
            dataset = _open(lm_cache, subset, split)
            for index in range(len(dataset)):
                assert pad not in dataset[index]["input_ids"]
