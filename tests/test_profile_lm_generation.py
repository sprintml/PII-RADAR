"""Sampling and scoring for the autoregressive profile LM."""

import pytest
import torch

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS, TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.profiles.lm import load_profile_lm_tokenizer
from src.edit_regen.data.profiles.serialization import render_profile
from src.edit_regen.evaluation.generation import (
    CollisionIndex,
    field_format_summary,
    GenerationMetrics,
    ReferenceCalibration,
    parse_profile_text,
)
from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS
from src.edit_regen.evaluation.profile_lm import (
    FORMAT_PREFIX,
    PROFILE_LM_GENERATION_SCHEMA,
    load_reference_cohort,
    save_reference_cohort,
    PROFILE_LM_HASH_KEY,
    GeneratedProfileSink,
    merge_format_summaries,
    merge_shard_metrics,
    annotate_parsed_profile,
    parse_generation,
    sample_profile_token_ids,
    score_generations,
)
from src.edit_regen.evaluation.profile_lm_recovery import (
    recover_cohort,
    split_first_profile,
)
from src.edit_regen.trainer.reporting import profile_lm_validation_logs


@pytest.fixture(scope="module")
def tokenizer():
    return load_profile_lm_tokenizer()


def _profile(index: int) -> dict[str, str]:
    values = {field: f"{field}{index}" for field in TEN_M_PROFILE_KEYS}
    values["region"] = "BR" if index % 2 else "DE"
    values["age"] = str(20 + index)
    values["cvv"] = f"{100 + index}"
    return values


def _render(index: int, *, order=None) -> str:
    keys = order or list(TEN_M_PROFILE_KEYS)
    text, _ = render_profile(
        _profile(index), keys, grammar=TEN_M_PROFILE_SCHEMA.grammar
    )
    return text


def _sample_ids(tokenizer, text: str) -> list[int]:
    """One generation as the sampler returns it: payload then EOS."""
    return [
        *tokenizer.encode(text, add_special_tokens=False),
        int(tokenizer.eos_token_id),
    ]


# --------------------------------------------------------------------------
# Parsing a sample
# --------------------------------------------------------------------------


def test_a_shuffled_sample_is_valid_unordered_and_invalid_ordered(tokenizer):
    order = list(reversed(TEN_M_PROFILE_KEYS))
    parsed = parse_generation(
        _sample_ids(tokenizer, _render(0, order=order)),
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
    )
    assert parsed.unordered_strict_generation_valid
    assert parsed.unordered_complete_schema
    assert not parsed.ordered_keys
    assert not parsed.strict_generation_valid
    assert parsed.eos_valid


def test_text_after_the_first_eos_is_trailing_output(tokenizer):
    ids = [
        *tokenizer.encode(_render(0), add_special_tokens=False),
        int(tokenizer.eos_token_id),
        *tokenizer.encode("region:XX", add_special_tokens=False),
    ]
    parsed = parse_generation(ids, tokenizer, profile_keys=TEN_M_PROFILE_KEYS)
    # The payload before EOS is the profile; what follows is counted, not parsed.
    assert parsed.eos_present and not parsed.eos_terminal and not parsed.eos_valid
    assert parsed.trailing_token_count > 0
    assert parsed.unordered_parse_valid


def test_a_malformed_sample_fails_every_validity_flag(tokenizer):
    parsed = parse_generation(
        _sample_ids(tokenizer, "region BR; sex female"),
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
    )
    assert not parsed.syntax_valid
    assert not parsed.unordered_schema_valid


# --------------------------------------------------------------------------
# Recovering roles and field ids for the collision index
# --------------------------------------------------------------------------


def test_annotating_a_sample_recovers_canonical_field_ids(tokenizer):
    order = list(reversed(TEN_M_PROFILE_KEYS))
    parsed = parse_generation(
        _sample_ids(tokenizer, _render(3, order=order)),
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
    )
    annotated = annotate_parsed_profile(
        parsed, tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    assert annotated is not None
    token_ids, roles, field_ids = annotated
    assert token_ids[-1] == tokenizer.eos_token_id
    assert len(token_ids) == len(roles) == len(field_ids)
    keys_by_field: dict[int, list[int]] = {}
    for token, role, field_id in zip(token_ids, roles, field_ids):
        if role == 1:
            keys_by_field.setdefault(field_id, []).append(token)
    for field_id, tokens in keys_by_field.items():
        assert tokenizer.decode(tokens).strip() == TEN_M_PROFILE_KEYS[field_id]


def test_a_sample_that_does_not_round_trip_is_not_offered_to_the_index(tokenizer):
    parsed = parse_generation(
        _sample_ids(tokenizer, "region:BR; region:DE"),
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
    )
    assert not parsed.unique_keys
    assert annotate_parsed_profile(parsed, tokenizer, profile_keys=TEN_M_PROFILE_KEYS) is None


def test_a_memorized_sample_collides_with_its_reference(tokenizer):
    index = CollisionIndex(
        hash_key=PROFILE_LM_HASH_KEY,
        profile_keys=TEN_M_PROFILE_KEYS,
        near_collision_threshold=16,
    )
    parsed = parse_generation(
        _sample_ids(tokenizer, _render(5)), tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    annotated = annotate_parsed_profile(
        parsed, tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    index.add_reference(*annotated, eos_token_id=int(tokenizer.eos_token_id))

    hit = index.query(*annotated, eos_token_id=int(tokenizer.eos_token_id))
    assert hit.exact_full_profile and hit.near_collision

    other = parse_generation(
        _sample_ids(tokenizer, _render(6)), tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    miss = index.query(
        *annotate_parsed_profile(other, tokenizer, profile_keys=TEN_M_PROFILE_KEYS),
        eos_token_id=int(tokenizer.eos_token_id),
    )
    assert not miss.exact_full_profile


# --------------------------------------------------------------------------
# Scoring a cohort
# --------------------------------------------------------------------------


def _reference(tokenizer, count: int = 8):
    reference = ReferenceCalibration(
        hash_key=PROFILE_LM_HASH_KEY, profile_keys=TEN_M_PROFILE_KEYS
    )
    collisions = CollisionIndex(
        hash_key=PROFILE_LM_HASH_KEY,
        profile_keys=TEN_M_PROFILE_KEYS,
        near_collision_threshold=16,
    )
    profiles = []
    for index in range(count):
        parsed = parse_generation(
            _sample_ids(tokenizer, _render(index)),
            tokenizer,
            profile_keys=TEN_M_PROFILE_KEYS,
        )
        reference.update(parsed)
        collisions.add_reference(
            *annotate_parsed_profile(parsed, tokenizer, profile_keys=TEN_M_PROFILE_KEYS),
            eos_token_id=int(tokenizer.eos_token_id),
        )
        profiles.append(parsed)
    return reference, collisions, profiles


def test_scoring_a_cohort_reports_unordered_validity_and_collisions(tokenizer):
    reference, collisions, profiles = _reference(tokenizer)
    samples = [
        # One memorized, one fresh, one shuffled, one broken.
        _sample_ids(tokenizer, _render(0)),
        _sample_ids(tokenizer, _render(99)),
        _sample_ids(tokenizer, _render(1, order=list(reversed(TEN_M_PROFILE_KEYS)))),
        _sample_ids(tokenizer, "not a profile at all"),
    ]
    result = score_generations(
        samples,
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
        reference=reference,
        collisions=collisions,
        reference_profiles=profiles,
    )
    assert result["sample_count"] == 4
    assert result["collision_evaluated"] == 3
    validity = result["generation"]["validity"]
    assert validity["unordered_strict_generation_valid"]["count"] == 3
    # Only the two emitted in schema order satisfy the canonical flag.
    assert validity["strict_generation_valid"]["count"] == 2
    assert validity["ordered_keys"]["count"] == 2
    collisions_out = result["generation"]["collisions"]
    assert collisions_out["evaluated"] == 3
    assert collisions_out["exact_full_profile_count"] == 1


def test_the_reporting_payload_keeps_one_slash_per_metric(tokenizer):
    reference, collisions, profiles = _reference(tokenizer)
    result = score_generations(
        [_sample_ids(tokenizer, _render(0))],
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
        reference=reference,
        collisions=collisions,
        reference_profiles=profiles,
    )
    result["elapsed_seconds"] = 1.0
    logs = profile_lm_validation_logs(result)
    assert logs["eval/sample_count"] == 1.0
    assert logs["eval/unordered_strict_valid"] == 1.0
    assert logs["eval/exact_collision_rate"] == 1.0
    assert logs["eval_field_presence/region"] == 1.0
    assert "eval_field_unique/email" in logs
    assert "eval_field_entropy/region" in logs
    assert all(isinstance(value, float) for value in logs.values())
    # W&B groups panels by the text before the first slash, so a per-field
    # family must be its own top-level section rather than a nested path.
    assert all(name.count("/") == 1 for name in logs)


# --------------------------------------------------------------------------
# The sampler
# --------------------------------------------------------------------------


class _EchoModel(torch.nn.Module):
    """Emits a fixed continuation, so the loop's framing can be checked."""

    def __init__(self, continuation: list[int]) -> None:
        super().__init__()
        self.continuation = list(continuation)
        self.config = torch.nn.Module()
        self.config.use_cache = False
        self.register_buffer("_anchor", torch.zeros(1))
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["input_ids"]
        rows = prompt.shape[0]
        tail = torch.tensor(
            [self.continuation] * rows, dtype=torch.long, device=prompt.device
        )
        return torch.cat([prompt, tail], dim=1)


def test_the_sampler_prompts_with_bos_and_returns_only_the_continuation(tokenizer):
    continuation = [7, 8, int(tokenizer.eos_token_id)]
    model = _EchoModel(continuation)
    samples = sample_profile_token_ids(
        model,
        tokenizer,
        count=5,
        batch_size=2,
        max_new_tokens=16,
        temperature=0.8,
        top_p=0.95,
        seed=11,
        device=torch.device("cpu"),
    )
    assert samples == [continuation] * 5
    # Three batches: 2, 2, 1 -- the last one is not padded up.
    assert [call["input_ids"].shape for call in model.calls] == [(2, 1), (2, 1), (1, 1)]
    for call in model.calls:
        assert torch.equal(
            call["input_ids"],
            torch.full_like(call["input_ids"], int(tokenizer.bos_token_id)),
        )
        assert call["do_sample"] is True
        assert call["temperature"] == 0.8
        assert call["top_p"] == 0.95
        # 0 means "no cut"; transformers spells that as None.
        assert call["top_k"] is None
        assert call["use_cache"] is True
        # transformers 5's generate takes no generator; seeding is global.
        assert "generator" not in call
    assert model.config.use_cache is False


def test_the_sampler_leaves_the_global_rng_where_it_found_it(tokenizer):
    """An in-loop validation must not reseed the run it is validating."""
    model = _EchoModel([int(tokenizer.eos_token_id)])
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    sample_profile_token_ids(
        model,
        tokenizer,
        count=2,
        batch_size=1,
        max_new_tokens=4,
        seed=99,
        device=torch.device("cpu"),
    )
    assert torch.equal(torch.get_rng_state(), before)


def test_the_sampler_refuses_a_degenerate_temperature(tokenizer):
    model = _EchoModel([int(tokenizer.eos_token_id)])
    with pytest.raises(ValueError, match="temperature"):
        sample_profile_token_ids(
            model,
            tokenizer,
            count=1,
            batch_size=1,
            max_new_tokens=4,
            temperature=0.0,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="top_p"):
        sample_profile_token_ids(
            model,
            tokenizer,
            count=1,
            batch_size=1,
            max_new_tokens=4,
            top_p=1.5,
            device=torch.device("cpu"),
        )


# --------------------------------------------------------------------------
# The persisted corpus
# --------------------------------------------------------------------------


def test_the_corpus_keeps_every_generation_with_its_flags(tokenizer, tmp_path):
    """100k samples are worth re-reading; the aggregate cannot be re-read."""
    import pyarrow as pa

    reference, collisions, profiles = _reference(tokenizer)
    samples = [
        _sample_ids(tokenizer, _render(0)),                                    # memorized
        _sample_ids(tokenizer, _render(1, order=list(reversed(TEN_M_PROFILE_KEYS)))),
        _sample_ids(tokenizer, "not a profile at all"),                        # junk
    ]
    path = tmp_path / "generated.arrow"
    sink = GeneratedProfileSink(path, flush_rows=2)
    result = score_generations(
        samples,
        tokenizer,
        profile_keys=TEN_M_PROFILE_KEYS,
        reference=reference,
        collisions=collisions,
        reference_profiles=profiles,
        sink=sink,
        index_offset=500,
    )
    assert sink.close() == 3
    assert path.exists() and not path.with_suffix(".arrow.partial").exists()

    with pa.memory_map(str(path), "r") as source:
        table = pa.ipc.open_file(source).read_all()
    assert table.schema.names == PROFILE_LM_GENERATION_SCHEMA.names
    assert table.num_rows == 3
    rows = table.to_pylist()
    # The index is the row's place in the *unsharded* cohort.
    assert [r["evaluation_index"] for r in rows] == [500, 501, 502]
    assert rows[0]["exact_full_profile"] and rows[0]["collision_evaluated"]
    assert rows[0]["ordered_keys"] and rows[1]["unordered_parse_valid"]
    assert not rows[1]["ordered_keys"]
    assert not rows[2]["syntax_valid"] and not rows[2]["collision_evaluated"]
    assert rows[2]["maximum_exact_field_overlap"] == -1
    # The values are readable back, which is what the corpus is for.
    assert dict(zip(rows[0]["keys"], rows[0]["values"]))["region"] == "DE"
    assert result["sample_count"] == 3


def test_sharded_metrics_merge_into_the_unsharded_answer(tokenizer, tmp_path):
    """Each shard calibrates against the whole reference, so it is not summed."""
    import json

    reference, collisions, profiles = _reference(tokenizer)
    samples = [_sample_ids(tokenizer, _render(i)) for i in range(4)]
    whole = score_generations(
        samples, tokenizer, profile_keys=TEN_M_PROFILE_KEYS,
        reference=reference, collisions=collisions, reference_profiles=profiles,
        include_state=True,
    )
    documents = []
    for shard, chunk in enumerate((samples[:2], samples[2:])):
        part = score_generations(
            chunk, tokenizer, profile_keys=TEN_M_PROFILE_KEYS,
            reference=reference, collisions=collisions, reference_profiles=profiles,
            include_state=True,
        )
        part.update(
            checkpoint_path="/tmp/model.pth",
            checkpoint_sha256="abc",
            profile_keys=list(TEN_M_PROFILE_KEYS),
            sampling={"temperature": 1.0},
            reference_state=reference.to_state(),
        )
        path = tmp_path / f"metrics.shard-0{shard}of02.json"
        path.write_text(json.dumps(part), encoding="utf-8")
        documents.append(path)

    merged = merge_shard_metrics(documents)
    assert merged["sample_count"] == 4
    assert merged["shard_count"] == 2
    assert merged["generation"]["validity"] == whole["generation"]["validity"]
    assert merged["generation"]["collisions"] == whole["generation"]["collisions"]
    assert merged["generation"]["fields"] == whole["generation"]["fields"]


def test_merging_shards_from_two_checkpoints_is_refused(tokenizer, tmp_path):
    import json

    reference, collisions, profiles = _reference(tokenizer)
    paths = []
    for shard, sha in enumerate(("abc", "def")):
        part = score_generations(
            [_sample_ids(tokenizer, _render(shard))], tokenizer,
            profile_keys=TEN_M_PROFILE_KEYS, reference=reference,
            collisions=collisions, reference_profiles=profiles, include_state=True,
        )
        part.update(
            checkpoint_path="/tmp/model.pth", checkpoint_sha256=sha,
            profile_keys=list(TEN_M_PROFILE_KEYS), sampling={},
            reference_state=reference.to_state(),
        )
        path = tmp_path / f"m.shard-0{shard}of02.json"
        path.write_text(json.dumps(part), encoding="utf-8")
        paths.append(path)
    with pytest.raises(ValueError, match="one checkpoint"):
        merge_shard_metrics(paths)


# --------------------------------------------------------------------------
# Recovering the first profile from a run-on cohort
# --------------------------------------------------------------------------


def test_recovery_cuts_at_the_first_repeated_key_not_at_the_first_junk():
    """The boundary is a repeated schema key, and junk before it survives.

    Cutting on a malformed segment instead would delete exactly the mistakes
    the format rates exist to measure.
    """
    text = (
        "age:50; sex:female; Alabaster tombstone; country:PL; "
        "city:Dobrowsk; age:56; region:PL"
    )
    recovered, record = split_first_profile(text, profile_keys=TEN_M_PROFILE_KEYS)
    assert recovered == (
        "age:50; sex:female; Alabaster tombstone; country:PL; city:Dobrowsk"
    )
    assert record["boundary"] == "repeated_key"
    assert record["malformed_segments"] == 1


def test_recovery_drops_the_half_written_field_when_nothing_repeats():
    """No repeat means the cap cut a value in half; that segment is not a field."""
    text = "age:50; sex:female; city:Dobrow"
    recovered, record = split_first_profile(text, profile_keys=TEN_M_PROFILE_KEYS)
    assert recovered == "age:50; sex:female"
    assert record["boundary"] == "token_cap"
    assert record["kept_fields"] == 2


def test_recovered_run_on_scores_as_the_profile_it_started_with(tokenizer):
    """A valid profile followed by a second one recovers to strictly valid."""
    first = _render(0)
    run_on = first + "; " + _render(1)
    samples, recovery = recover_cohort(
        [run_on], tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    assert recovery["boundary_repeated_key"] == 1
    parsed = parse_generation(
        samples[0], tokenizer, profile_keys=TEN_M_PROFILE_KEYS
    )
    assert parsed.text == first
    assert parsed.eos_terminal
    assert parsed.unordered_strict_generation_valid


# --------------------------------------------------------------------------
# The shared reference cohort
# --------------------------------------------------------------------------


def test_saved_cohort_scores_identically_to_the_one_built_in_process(
    tokenizer, tmp_path
):
    """A shard that loads the cohort must get the same answer as one that builds it.

    This is the whole point of sharing it: 32 shards were each repeating the
    same deterministic decode and parse, so the saved cohort has to be
    indistinguishable from the built one, not merely close.
    """
    reference, collisions, profiles = _reference(tokenizer)
    fields = [field for field in TEN_M_IDENTIFIER_FIELDS if field in TEN_M_PROFILE_KEYS]
    reference_format, _ = field_format_summary(
        profiles, fields, None, prefix=FORMAT_PREFIX
    )
    samples = [_sample_ids(tokenizer, _render(index)) for index in range(4)]

    built = score_generations(
        samples, tokenizer, profile_keys=TEN_M_PROFILE_KEYS,
        reference=reference, collisions=collisions, reference_profiles=profiles,
    )

    path = save_reference_cohort(
        tmp_path / "cohort.json.gz",
        reference=reference, collisions=collisions,
        reference_format=reference_format,
        profile_keys=TEN_M_PROFILE_KEYS, count=len(profiles),
        format_inventories=None,
    )
    loaded_reference, loaded_collisions, loaded_format = load_reference_cohort(
        path, profile_keys=TEN_M_PROFILE_KEYS, count=len(profiles),
        format_inventories=None,
    )
    shared = score_generations(
        samples, tokenizer, profile_keys=TEN_M_PROFILE_KEYS,
        reference=loaded_reference, collisions=loaded_collisions,
        reference_profiles=(), reference_format=loaded_format,
    )

    assert shared["generation"] == built["generation"]
    assert shared["format"] == built["format"]
    assert shared["format_reference"] == built["format_reference"]
    assert shared["collision_evaluated"] == built["collision_evaluated"]


def test_a_cohort_of_a_different_size_or_inventory_is_refused(tokenizer, tmp_path):
    """Silently pairing a run with someone else's calibration would move every rate."""
    reference, collisions, profiles = _reference(tokenizer)
    path = save_reference_cohort(
        tmp_path / "cohort.json.gz",
        reference=reference, collisions=collisions, reference_format={},
        profile_keys=TEN_M_PROFILE_KEYS, count=len(profiles),
        format_inventories=["a.json"],
    )
    with pytest.raises(ValueError, match="reference profiles"):
        load_reference_cohort(
            path, profile_keys=TEN_M_PROFILE_KEYS, count=len(profiles) + 1,
            format_inventories=["a.json"],
        )
    with pytest.raises(ValueError, match="format inventory"):
        load_reference_cohort(
            path, profile_keys=TEN_M_PROFILE_KEYS, count=len(profiles),
            format_inventories=["b.json"],
        )


def test_pooled_format_rates_weight_by_the_values_each_shard_scored():
    """Averaging shard rates directly would misweight an unevenly stated field."""
    merged = merge_format_summaries(
        [
            {"format/postcode/template_rate": 1.0, "format/postcode/values": 900.0},
            {"format/postcode/template_rate": 0.0, "format/postcode/values": 100.0},
        ],
        sample_counts=[1000, 1000],
    )
    assert merged["format/postcode/values"] == 1000.0
    # 0.9, not the 0.5 an average of the two rates would give.
    assert merged["format/postcode/template_rate"] == pytest.approx(0.9)
