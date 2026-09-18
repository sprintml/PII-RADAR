"""Contract of the replacement-warmup stage: profile pairs as documents.

The source profile is the document, the target profile the conditioning, every
value an edit span whose CTC target is the target's value; every target is a
distinct profile of the pool split while sources may recur; the document's
fields are shuffled once per pair while the encoder reads the whole target
profile in schema order; a source agreeing with the target on any shared field
is redrawn; a field the frames cannot hold is dropped from both renderings; the
cache loads through the natural reader; the in-loop validation reports per
field under ``eval/``.
"""

import json
import random
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS, TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.natural import required_upsample_factor
from src.edit_regen.data.replacement_warmup import (
    DOCUMENT_GRAMMAR,
    WARMUP_ALGORITHM,
    WARMUP_ALGORITHM_V2,
    CachedReplacementWarmupDataset,
    build_replacement_warmup_cache,
    render_pair,
    render_pair_documents,
    shared_values,
    stated_fields,
    target_order,
)
from src.edit_regen.data.profiles.pool import ProfilePool, materialize_pool
from src.edit_regen.evaluation.regen.replacement import evaluate_gold_span_replacement
from src.edit_regen.trainer import replacement_callbacks
from src.edit_regen.trainer.replacement_callbacks import ReplacementWarmupValidationCallback
from src.edit_regen.trainer.reporting import warmup_validation_logs

from tests.test_regen_objective import TinyConditionedModel, _tiny_batch
from tests.test_template_data import POOL_COLUMNS, _profile

SOURCE = dict(given_name="Maria", last_name="Dias", email="maria@example.org", age="69",
              city="Lagoa Real", postcode="46425-000", cvv="252", state="")
TARGET = dict(given_name="John", last_name="Smith", email="john@example.org", age="42",
              city="Leeds", postcode=None, cvv="118", state="West Yorkshire")


def _write_pool(root, subset, count):
    """The template fixture's pool with `cvv`, `card_expiry` and `region` varied.

    The fixture holds those three constant, which the pairing would reject on
    every draw.
    """
    rows = [{**_profile(subset, index), "cvv": f"{100 + index}",
             "card_expiry": f"{index % 12 + 1:02d}/{30 + index % 9}", "region": f"R{index % 7}"}
            for index in range(count)]
    table = pa.Table.from_pylist(rows, schema=pa.schema([pa.field(name, pa.string()) for name in POOL_COLUMNS]))
    directory = root / subset / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(table, directory / "part-00000.parquet")


def _qwen():
    from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION
    from src.edit_regen.models.regen import RegenTokenizer

    return RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, local_files_only=True)


def _encoder():
    from transformers import AutoTokenizer

    from src.edit_regen.config.arguments import MODERNBERT_REPOSITORY, MODERNBERT_REVISION

    return AutoTokenizer.from_pretrained(MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION,
                                         local_files_only=True, padding_side="right")


def test_stated_fields_are_the_intersection_in_schema_order():
    fields = stated_fields(SOURCE, TARGET)
    # `postcode` is unstated on the target, `state` empty on the source.
    assert fields == ["given_name", "last_name", "email", "age", "city", "cvv"]
    assert fields == [key for key in TEN_M_PROFILE_KEYS if key in fields]
    # A value holding the field separator cannot be rendered on either side.
    assert "city" not in stated_fields({**SOURCE, "city": "Lagoa; Real"}, TARGET)
    assert shared_values(SOURCE, TARGET, fields) == []
    assert shared_values(SOURCE, {**TARGET, "age": 69, "cvv": "252"}, fields) == ["age", "cvv"]


def test_pair_documents_render_one_value_span_per_field_in_the_given_order():
    keys = ["email", "given_name", "age"]
    source, target, spans = render_pair_documents(SOURCE, TARGET, keys)
    assert source == "email: maria@example.org; given_name: Maria; age: 69"
    assert target == "email: john@example.org; given_name: John; age: 42"
    assert [span["pii_type"] for span in spans] == keys
    for span in spans:
        assert source[span["source_start"]:span["source_end"]] == str(SOURCE[span["pii_type"]])
        assert target[span["target_start"]:span["target_end"]] == str(TARGET[span["pii_type"]])
    assert DOCUMENT_GRAMMAR.pair == ": " and DOCUMENT_GRAMMAR.field == "; "
    with pytest.raises(ValueError, match="at least one field"):
        render_pair_documents(SOURCE, TARGET, [])


class _Pool:
    """A few fixed profiles, in the shape ``ProfilePool`` hands out."""

    def __init__(self, profiles):
        self.profiles = profiles
        self.calls = 0

    def split_size(self, split):
        return len(self.profiles)

    def nth(self, split, index):
        return self.profiles[index]

    def sample(self, rng, split, required, *, exclude=None, attempts=1000):
        self.calls += 1
        while True:
            identity, profile = self.profiles[rng.randrange(len(self.profiles))]
            if identity != exclude:
                return identity, profile


def _render(pool, qwen, encoder, *, seed=1, ordinal=0, upsample_factor=2, targets=None):
    # Pair `n` conditions on profile `n` of the pool (wrapping, so a two-profile
    # pool serves many ordinals); the real build uses a permutation instead.
    targets = targets or {"train": [n % len(pool.profiles) for n in range(64)]}
    return render_pair("train", ordinal, pool=pool, targets=targets, qwen=qwen, encoder=encoder,
                       keys=TEN_M_PROFILE_SCHEMA.keys, seed=seed, upsample_factor=upsample_factor)


def test_spaced_grammar_keeps_the_edit_on_the_value_tokens():
    """`': ' ' Maria'` -- the colon stays a copy anchor, and so does the space before digits."""
    qwen, encoder = _qwen(), _encoder()
    pool = _Pool([("profiles:b", TARGET), ("profiles:a", SOURCE)])
    record, counts = _render(pool, qwen, encoder)
    assert record is not None and counts["train/pairs"] == 1
    assert (record["input_profile_id"], record["label_profile_id"]) == ("profiles:a", "profiles:b")
    fields = [span["pii_type"] for span in record["char_spans"]]
    assert sorted(fields) == sorted(stated_fields(SOURCE, TARGET))
    assert fields != stated_fields(SOURCE, TARGET) or len(fields) < 3  # shuffled
    assert [span["pii_type"] for span in record["edit_spans"]] == fields
    for edit in record["edit_spans"]:
        source_tokens = [qwen.decode([token]) for token in record["input_ids"][edit["source_start"]:edit["source_end"]]]
        target_tokens = [qwen.decode([token]) for token in edit["target_ids"]]
        source_value, target_value = SOURCE[edit["pii_type"]], TARGET[edit["pii_type"]]
        # Every token of the span belongs to the value; no colon, no separator.
        assert "".join(source_tokens).strip() == str(source_value)
        assert "".join(target_tokens).strip() == str(target_value)
        assert all(":" not in token and ";" not in token for token in source_tokens + target_tokens)
        # The value may start with its own space token; a digit run does not.
        if str(source_value)[0].isdigit():
            assert source_tokens[0] != " "
    # Labels: copy everywhere but the value tokens.
    edited = {position for edit in record["edit_spans"]
              for position in range(edit["source_start"], edit["source_end"])}
    for position, label in enumerate(record["labels"]):
        assert (label != qwen.copy_token_id) == (position in edited)
    # Splicing the targets back reproduces the target document exactly.
    spliced, cursor = [], 0
    for edit in record["edit_spans"]:
        spliced.extend(record["input_ids"][cursor:edit["source_start"]])
        spliced.extend(edit["target_ids"])
        cursor = edit["source_end"]
    spliced.extend(record["input_ids"][cursor:])
    assert spliced == record["target_input_ids"]
    # The encoder is not shuffled: it reads the whole target profile in schema
    # order and the pool's compact grammar, fields absent from the document
    # included (`state` is unstated on the source, so the document lacks it).
    text = encoder.decode(record["encoder_input_ids"], skip_special_tokens=True)
    stated = [(key, str(TARGET[key])) for key in TEN_M_PROFILE_KEYS if TARGET.get(key) not in (None, "")]
    assert text == TEN_M_PROFILE_SCHEMA.grammar.render(stated)
    assert "state:West Yorkshire" in text and "state" not in record["source_text"]
    assert record["encoder_input_ids"][0] == encoder.cls_token_id
    assert record["document_id"] == "pair:train:0"


def test_field_order_is_seeded_per_pair_and_independent_of_the_profile_draw():
    qwen, encoder = _qwen(), _encoder()
    pool = _Pool([("profiles:b", TARGET), ("profiles:a", SOURCE)])
    first, _ = _render(pool, qwen, encoder, seed=3, ordinal=5)
    again, _ = _render(pool, qwen, encoder, seed=3, ordinal=5)
    assert first == again
    orders = {tuple(span["pii_type"] for span in _render(pool, qwen, encoder, seed=3, ordinal=n)[0]["char_spans"])
              for n in range(12)}
    assert len(orders) > 1


def test_a_source_sharing_a_value_with_the_target_is_redrawn():
    qwen, encoder = _qwen(), _encoder()
    # `b` agrees with `a` on `city` and with `c` on `last_name` (and more), so
    # `a` and `c` pair only with each other, and target `b` has no source at all.
    same_city = {**TARGET, "given_name": "Ana", "city": SOURCE["city"]}
    pool = _Pool([("profiles:a", SOURCE), ("profiles:b", same_city), ("profiles:c", TARGET)])
    rendered = {name: _render(pool, qwen, encoder, seed=7, ordinal=n, targets={"train": [0, 1, 2]})
                for n, name in enumerate("abc")}
    for name in "ac":
        record, counts = rendered[name]
        assert record is not None and record["label_profile_id"] == f"profiles:{name}"
        assert {record["input_profile_id"], record["label_profile_id"]} == {"profiles:a", "profiles:c"}
        assert counts["train/unchanged_spans"] == 0
        for edit in record["edit_spans"]:
            assert list(edit["target_ids"]) != record["input_ids"][edit["source_start"]:edit["source_end"]]
    # The target is fixed; only the source is redrawn, and the draws run out
    # for `b` rather than writing a copy-through span.
    record, counts = rendered["b"]
    assert record is None and counts["skipped_no_distinct_source"] == 1
    assert pool.calls >= 2 + 64
    record, counts = _render(_Pool([("profiles:a", SOURCE), ("profiles:b", same_city)]), qwen, encoder)
    assert record is None and counts["skipped_no_distinct_source"] == 1


def test_pool_enumeration_visits_every_profile_of_a_split_once(tmp_path):
    pool_root = tmp_path / "pool"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    materialized = materialize_pool(pool_root, ("profiles", "mockaroo_profiles"), tmp_path, TEN_M_PROFILE_SCHEMA.keys)
    pool = ProfilePool({subset: entry["path"] for subset, entry in materialized.items()},
                       validation_size=4, split_seed=1)
    assert pool.split_size("train") == 72 and pool.split_size("validation") == 8
    identities = {split: [pool.nth(split, index)[0] for index in range(pool.split_size(split))]
                  for split in ("train", "validation")}
    assert len(set(identities["train"])) == 72 and len(set(identities["validation"])) == 8
    assert not set(identities["train"]) & set(identities["validation"])
    with pytest.raises(IndexError):
        pool.nth("train", 72)
    # The target order is a seeded permutation, the split's own.
    order = target_order(72, "train", seed=5).tolist()
    assert sorted(order) == list(range(72)) and order != list(range(72))
    assert order == target_order(72, "train", seed=5).tolist()
    assert order != target_order(72, "validation", seed=5).tolist()


def test_over_capacity_field_is_dropped_from_both_sides_and_the_pair_kept():
    qwen, encoder = _qwen(), _encoder()
    # One-token source name against a many-token target name needs more than
    # two frames per token.
    wide = {**TARGET, "given_name": "Wolfeschlegelsteinhausenbergerdorff"}
    pool = _Pool([("profiles:b", wide), ("profiles:a", SOURCE)])
    record, counts = _render(pool, qwen, encoder)
    assert record is not None
    assert counts["skipped_field_given_name"] == 1
    fields = [span["pii_type"] for span in record["char_spans"]]
    assert "given_name" not in fields and "city" in fields
    assert "given_name" not in record["source_text"] and "given_name" not in record["target_text"]
    assert all(required_upsample_factor(edit) <= 2 for edit in record["edit_spans"])
    # The encoder still states the dropped field: its input is the whole
    # target profile, whatever the document renders.
    text = encoder.decode(record["encoder_input_ids"], skip_special_tokens=True)
    assert "given_name:Wolfeschlegelsteinhausenbergerdorff" in text and "city:Leeds" in text
    # The draw is decided before any field is dropped, so it is unchanged.
    plain, _ = _render(_Pool([("profiles:b", TARGET), ("profiles:a", SOURCE)]), qwen, encoder)
    assert (record["input_profile_id"], record["label_profile_id"]) == (plain["input_profile_id"], plain["label_profile_id"])

    # Every field over capacity: the pair is dropped, not written with no span.
    record, counts = _render(pool, qwen, encoder, upsample_factor=0)
    assert record is None
    assert counts["skipped_no_fields"] == 1


def test_build_and_load_miniature_cache(tmp_path):
    pool_root, cache = tmp_path / "pool", tmp_path / "cache"
    _write_pool(pool_root, "profiles", 40)
    _write_pool(pool_root, "mockaroo_profiles", 40)
    manifest = build_replacement_warmup_cache(
        cache_path=cache, train_pairs=12, validation_pairs=4, profile_root=pool_root,
        profile_cache=None, validation_size=4, split_seed=1, workers=1, chunk_size=5,
        upsample_factor=2, anglophone_profiles=0,
    )
    skipped = sum(value for key, value in manifest["skipped"].items() if not key.startswith("field_"))
    assert manifest["split_counts"]["train"] + manifest["split_counts"]["validation"] + skipped == 16
    assert manifest["split_counts"]["validation"] >= 1
    assert manifest["algorithm"] == WARMUP_ALGORITHM
    assert manifest["upsample_factor"] == 2
    assert 1 <= manifest["max_required_upsample_factor"] <= 2
    assert manifest["document_serialization"] == "plain-key-value-v1"
    assert manifest["encoder_serialization"] == "plain-key-value-v2"
    assert manifest["requested_pairs"] == {"train": 12, "validation": 4}
    assert manifest["statistics"]["train"]["pairs"] == manifest["split_counts"]["train"]
    assert manifest["statistics"]["train"].get("unchanged_spans", 0) == 0
    assert manifest["max_source_draws"] == 64
    assert manifest["profile_split_sizes"] == {"train": 72, "validation": 8}
    for split in ("train", "validation"):
        statistics = manifest["statistics"][split]
        assert statistics["distinct_targets"] == manifest["split_counts"][split]
        assert 1 <= statistics["distinct_sources"] <= manifest["split_counts"][split]

    tokenizer = _qwen()
    for split in ("train", "validation"):
        dataset = CachedReplacementWarmupDataset(cache_path=cache, split=split, tokenizer=tokenizer)
        assert dataset.carries_edit_spans
        assert len(dataset) == manifest["split_counts"][split]
        dataset.validate_upsample_factor(2)
        targets = [dataset[index]["label_user_id"] for index in range(len(dataset))]
        assert len(set(targets)) == len(targets)
        for index in range(len(dataset)):
            row = dataset[index]
            assert row["document_id"] == f"pair:{split}:{row['source_index']}"
            assert row["user_id"] != row["label_user_id"]
            fields = [span["pii_type"] for span in row["char_spans"]]
            assert fields and set(fields) <= set(TEN_M_PROFILE_KEYS)
            assert [span["pii_type"] for span in row["edit_spans"]] == fields
            spliced, cursor = [], 0
            for edit in row["edit_spans"]:
                assert list(edit["target_ids"]) != row["input_ids"][edit["source_start"]:edit["source_end"]]
                spliced.extend(row["input_ids"][cursor:edit["source_start"]])
                spliced.extend(edit["target_ids"])
                cursor = edit["source_end"]
            spliced.extend(row["input_ids"][cursor:])
            assert spliced == row["target_input_ids"]
            assert tokenizer.decode(row["input_ids"][:-1]) == row["source_text"]
    with pytest.raises(RuntimeError, match="upsample_factor"):
        CachedReplacementWarmupDataset(cache_path=cache, split="train").validate_upsample_factor(0)

    recorded = json.loads((cache / "manifest.json").read_text())
    (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": "template-profile-independent-spans-v4"}))
    with pytest.raises(RuntimeError, match=r"(?s)algorithm.*precompute_replacement_warmup"):
        CachedReplacementWarmupDataset(cache_path=cache, split="train")
    # The previous generation, whose targets could recur, still loads.
    (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": WARMUP_ALGORITHM_V2}))
    assert len(CachedReplacementWarmupDataset(cache_path=cache, split="train")) == manifest["split_counts"]["train"]

    # A split cannot hold more pairs than the pool split has profiles.
    with pytest.raises(ValueError, match="73 exceeds the 72 train profiles"):
        build_replacement_warmup_cache(
            cache_path=tmp_path / "too_many", train_pairs=73, validation_pairs=1, profile_root=pool_root,
            profile_cache=None, validation_size=4, split_seed=1, workers=1, anglophone_profiles=0,
        )


# --------------------------------------------------------------------------
# In-loop validation
# --------------------------------------------------------------------------


class _Scorer:
    fields = ("email",)

    def template_seen(self, field, value):
        return field == "email" and value.startswith("4")


def _diagnostic_batch():
    batch = _tiny_batch()
    batch["edit_spans"] = [
        [{"source_start": 1, "source_end": 2, "target_ids": [4, 5], "pii_type": "email"}],
        [],
        # The target equals the source tokens: a copy-through span.
        [{"source_start": 0, "source_end": 2, "target_ids": [7, 8], "pii_type": "age"}],
    ]
    return batch


def test_gold_span_diagnostic_tallies_per_field():
    torch.manual_seed(0)
    model = TinyConditionedModel()

    def collator(items):
        return _diagnostic_batch()

    collator.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(str(token) for token in ids))
    result = evaluate_gold_span_replacement(
        model=model, dataset=[None], collator=collator, device="cpu",
        num_samples=1, batch_size=8, scorer=_Scorer(),
    )
    assert result["spans"] == 2
    assert set(result["per_field"]) == {"age", "email"}
    email, age = result["per_field"]["email"], result["per_field"]["age"]
    assert email["spans"] == 1 and email["changed_spans"] == 1
    assert age["spans"] == 1 and age["changed_spans"] == 0 and age["exact_changed"] == 0
    assert email["format_spans"] == 1 and email["format_reference"] == 1
    assert "format_spans" not in age
    assert email["target_tokens"] == 2 and age["target_tokens"] == 2
    assert result["ctc_loss"] > 0
    assert result["examples"][0]["type"] in {"email", "age"}
    # Exact match is on decoded text, so the counts agree with the span tallies.
    assert email["exact"] + age["exact"] == result["exact_spans"]
    assert model.training


def _result():
    return {
        "sample_count": 100, "elapsed_seconds": 3.5,
        "ctc_diagnostic": {
            "spans": 5, "empty_span_fraction": 0.2, "token_error_rate": 0.4, "ctc_loss": 1.25,
            "per_field": {
                "email": {"spans": 3, "changed_spans": 3, "exact": 1, "exact_changed": 1,
                          "length_match": 2, "output_tokens": 7, "target_tokens": 6,
                          "format_spans": 3, "format_valid": 2, "format_reference": 3},
                "sex": {"spans": 2, "changed_spans": 1, "exact": 2, "exact_changed": 1,
                        "length_match": 2, "output_tokens": 2, "target_tokens": 2},
            },
            "examples": [{"type": "email", "target": "a@b.c", "prediction": "a@b"}],
        },
    }


def test_warmup_logs_keep_aggregates_in_eval_and_give_each_field_family_a_section():
    """W&B sections are the text before the first slash, so a hundred per-field
    panels in one `eval` section become one section per metric family."""
    logs = warmup_validation_logs(_result())
    assert all(isinstance(value, float) for value in logs.values())
    aggregates = {name for name in logs if name.startswith("eval/")}
    assert aggregates == {
        "eval/ctc_loss", "eval/sample_count", "eval/elapsed_seconds", "eval/spans",
        "eval/changed_spans", "eval/field_acc", "eval/field_acc_changed", "eval/length",
        "eval/length_ratio", "eval/empty_span_fraction", "eval/token_error_rate",
        "eval/formatting", "eval/formatting_reference",
    }
    assert logs["eval/field_acc"] == pytest.approx(3 / 5)
    assert logs["eval/field_acc_changed"] == pytest.approx(2 / 4)
    assert logs["eval/length"] == pytest.approx(4 / 5)
    assert logs["eval/length_ratio"] == pytest.approx(9 / 8)
    assert logs["eval/ctc_loss"] == pytest.approx(1.25)
    assert logs["eval/spans"] == 5.0
    # Per-field families, one section each.
    assert logs["eval_field_acc/email"] == pytest.approx(1 / 3)
    assert logs["eval_field_acc/sex"] == pytest.approx(1.0)
    assert logs["eval_field_acc_changed/sex"] == pytest.approx(1.0)
    assert logs["eval_length/email"] == pytest.approx(2 / 3)
    # Format validity is scored on identifier fields only, next to the gold
    # values' rate on the same spans.
    assert logs["eval/formatting"] == pytest.approx(2 / 3)
    assert logs["eval/formatting_reference"] == pytest.approx(1.0)
    assert logs["eval_formatting/email"] == pytest.approx(2 / 3)
    assert logs["eval_formatting_reference/email"] == pytest.approx(1.0)
    assert "eval_formatting/sex" not in logs
    assert not any(name.count("/") > 1 for name in logs)
    assert all(
        name.split("/")[0] in {
            "eval", "eval_field_acc", "eval_field_acc_changed", "eval_length",
            "eval_formatting", "eval_formatting_reference",
        }
        for name in logs
    )
    assert "eval/examples" not in logs


def test_warmup_callback_validates_at_step_one_every_n_steps_and_at_the_end(tmp_path, monkeypatch):
    monkeypatch.setattr(replacement_callbacks.InventoryScorer, "load",
                        classmethod(lambda cls, *paths, required_fields=(): _Scorer()))
    validated, posted = [], []
    monkeypatch.setattr(replacement_callbacks, "evaluate_gold_span_replacement",
                        lambda **kwargs: validated.append(kwargs) or _result()["ctc_diagnostic"])
    monkeypatch.setattr(replacement_callbacks, "log_validation_metrics",
                        lambda **kwargs: posted.append(kwargs) or True)
    callback = ReplacementWarmupValidationCallback(
        paired_dataset=[None] * 300, every=100, samples=100, format_inventories=["x.json"],
    )
    callback.trainer = SimpleNamespace(
        model="model", data_collator="collator",
        accelerator=SimpleNamespace(unwrap_model=lambda model: model),
    )
    args = SimpleNamespace(device="cpu", output_dir=str(tmp_path), per_device_train_batch_size=8)
    for step in (1, 50, 100, 150):
        callback.on_step_end(args, SimpleNamespace(global_step=step, epoch=step / 200), None)
    callback.on_train_end(args, SimpleNamespace(global_step=150, epoch=0.75), None)
    assert [call["num_samples"] for call in validated] == [100, 100, 100]
    assert validated[0]["scorer"].fields == ("email",)
    records = [json.loads(line) for line in (tmp_path / "validation.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 100, 150]
    assert records[0]["sample_count"] == 100 and records[0]["scope"] == "replacement-warmup-validation"
    assert [call["step"] for call in posted] == [1, 100, 150]
    assert posted[0]["values"]["eval/field_acc"] == pytest.approx(3 / 5)
    with pytest.raises(ValueError, match="positive"):
        ReplacementWarmupValidationCallback(paired_dataset=[], every=0, samples=1, format_inventories=["x"])
