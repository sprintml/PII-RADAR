"""End-to-end tests for the two-phase profile-reconstruction evaluation.

The decode phase needs a GPU under Slurm, so these tests build its Arrow
artifacts directly and exercise the CPU metrics phase against them.
"""

import csv
import json

import pyarrow as pa
import pytest

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
)
from src.edit_regen.data.profiles.serialization import annotate_offsets, render_profile
from src.edit_regen.evaluation.profile_reconstruction import artifacts
from src.edit_regen.evaluation.profile_reconstruction.decode import (
    _batch_spans,
    shard_bounds,
)
from src.edit_regen.evaluation.profile_reconstruction.formats import value_template
from src.edit_regen.evaluation.profile_reconstruction.metrics import compute_metrics


TOKENIZER = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
LATENT_DIM = 4


def _tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            TOKENIZER, revision=REVISION, padding_side="right"
        )
    except Exception as error:  # pragma: no cover - offline environment
        pytest.skip(f"decoder tokenizer unavailable: {error}")


def _profile(index: int) -> dict[str, str]:
    return {
        "age": str(30 + index),
        "blood_type": "o-",
        "first_name": f"Ada{index}",
        "last_name": "Lovelace",
        "sex": "female",
    }


def _annotate(tokenizer, values: dict[str, str]) -> dict[str, list[int]]:
    """Tokenize one profile and label each token's role and field.

    Uses the production renderer and annotator so the fixture's spans are the
    ones the cache builder would have written -- a token that merely overlaps a
    value belongs to it, which is how a value's leading space is labelled.
    """
    text, spans = render_profile(values, PROFILE_KEYS)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = list(encoded["input_ids"])
    roles, field_ids = annotate_offsets(
        list(encoded["offset_mapping"]), spans, source_index=0
    )
    token_ids.append(int(tokenizer.eos_token_id))
    roles.append(PROFILE_TOKEN_ROLE_OTHER)
    field_ids.append(PROFILE_NO_FIELD_ID)
    return {"input_ids": token_ids, "roles": roles, "field_ids": field_ids}


def decode_spec(
    *, profiles, routes, variational=True, cohort=3, shard_count=1
):
    """Build a spec the production digest accepts, so tests share its identity."""
    return {
        "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
        "experiment_name": "unit_test_run",
        "checkpoint_sha256": "0" * 64,
        "cache_manifest_sha256": "1" * 64,
        "profile_keys": list(PROFILE_KEYS),
        "routes": list(routes),
        "variational": variational,
        "latent_dim": LATENT_DIM if variational else 0,
        "latent_slots": 1 if variational else 0,
        "latent_width": LATENT_DIM if variational else 0,
        "encoder_output_slots": 1,
        "seed": 91731,
        "requested_profiles": profiles,
        "heldout_split_rows": profiles,
        "total_profiles": profiles,
        "shard_count": shard_count,
        "batch_size": 2,
        "conditioning_cohort_size": cohort,
        "decoder_tokenizer": {"repository": TOKENIZER, "revision": REVISION},
        "eval_tasks": ["privasis_zero_profile_pairs_validation"],
    }


def shard_manifest(spec, spec_id, *, rank, start, stop, retrieval):
    """Complete one shard's manifest with the per-rank facts."""
    return {
        **spec,
        "decode_spec_id": spec_id,
        "checkpoint_path": "outputs/unit_test/model.pth",
        "git_commit": None,
        "shard_rank": rank,
        "shard_start": start,
        "shard_stop": stop,
        "profiles": stop - start,
        "retrieval": retrieval,
        "retrieval_cohort_size": retrieval["cohort_size"],
        "slurm_job_id": "1",
        "maximum_gpu_memory_mib": 0.0,
        "decode_seconds": 1.0,
    }


def route_columns(rows, routes, tokenizer, *, offset=0, corrupt_route=True):
    """Lay out one shard's (profile, route) rows in the persisted schema."""
    columns = {name: [] for name in artifacts.routes_schema().names}
    for route in routes:
        for index, row in enumerate(rows):
            predicted = list(row["input_ids"])
            if route.startswith("shuffled") and corrupt_route:
                # Break the first value token so the control scores worse.
                predicted[row["roles"].index(2)] = int(tokenizer.eos_token_id)
            columns["global_row"].append(offset + index)
            columns["source_index"].append(100 + offset + index)
            columns["source_id"].append(f"row-{offset + index}")
            columns["route"].append(route)
            columns["draw_index"].append(-1)
            columns["length"].append(len(row["input_ids"]))
            columns["target_ids"].append(row["input_ids"])
            columns["predicted_ids"].append(predicted)
            columns["profile_token_roles"].append(row["roles"])
            columns["profile_field_ids"].append(row["field_ids"])
            columns["token_ce_sum"].append(0.5 * len(row["input_ids"]))
            columns["token_count"].append(len(row["input_ids"]))
    return columns


def posterior_columns(count, *, offset=0):
    return {
        "global_row": list(range(offset, offset + count)),
        "source_index": [100 + offset + index for index in range(count)],
        "posterior_mean": [
            [0.1 * (offset + index + 1)] * LATENT_DIM for index in range(count)
        ],
        "posterior_log_variance": [[0.0] * LATENT_DIM] * count,
    }


def retrieval_columns(size):
    return {
        "row": list(range(size)),
        "source_index": [100 + index for index in range(size)],
        # Diagonal is strictly lowest, so retrieval is perfect.
        "value_cross_entropy": [
            [0.1 if row == column else 1.0 for column in range(size)]
            for row in range(size)
        ],
    }


def publish_shard(
    decode_dir,
    spec,
    spec_id,
    *,
    rank,
    start,
    stop,
    routes,
    posterior=None,
    retrieval=None,
):
    """Publish one rank's bundle exactly the way the decode phase does."""
    with artifacts.decode_bundle(decode_dir, rank) as bundle:
        with bundle.shard_writer(
            artifacts.shard_name(artifacts.KIND_ROUTES, rank),
            artifacts.routes_schema(),
        ) as writer:
            writer.write(routes)
        if posterior is not None:
            with bundle.shard_writer(
                artifacts.shard_name(artifacts.KIND_POSTERIOR, rank),
                artifacts.posterior_schema(),
            ) as writer:
                writer.write(posterior)
        if retrieval is not None:
            with bundle.shard_writer(
                artifacts.shard_name(artifacts.KIND_RETRIEVAL, rank),
                artifacts.retrieval_schema(),
            ) as writer:
                writer.write(retrieval)
        record = (
            {
                "expected": True,
                "reason": "written",
                "file": artifacts.shard_name(artifacts.KIND_RETRIEVAL, rank),
                "cohort_size": len(retrieval["row"]),
            }
            if retrieval is not None
            else {
                "expected": False,
                "reason": "disabled",
                "file": None,
                "cohort_size": 0,
            }
        )
        return bundle.commit(
            shard_manifest(
                spec, spec_id, rank=rank, start=start, stop=stop, retrieval=record
            ),
            completion_name=artifacts.manifest_name(rank),
        )


def _write_decode_artifacts(
    run_dir,
    tokenizer,
    *,
    profiles=4,
    corrupt_route=True,
    variational=True,
    retrieval=True,
):
    """Publish a complete single-rank decode bundle."""
    rows = [_annotate(tokenizer, _profile(index)) for index in range(profiles)]
    routes = (
        ["posterior_mean", "shuffled_posterior_mean"]
        if variational
        else ["deterministic", "shuffled_deterministic"]
    )
    cohort = 3 if retrieval else None
    spec = decode_spec(
        profiles=profiles, routes=routes, variational=variational, cohort=cohort
    )
    spec_id = artifacts.decode_spec_id(spec)
    decode_dir = artifacts.decode_dir(run_dir, spec_id)
    publish_shard(
        decode_dir,
        spec,
        spec_id,
        rank=0,
        start=0,
        stop=profiles,
        routes=route_columns(
            rows, routes, tokenizer, corrupt_route=corrupt_route
        ),
        posterior=posterior_columns(profiles) if variational else None,
        retrieval=retrieval_columns(cohort) if retrieval else None,
    )
    return routes, rows


def _identifier_profile(index: int) -> dict[str, str]:
    """A profile stating scored identifier fields, in PROFILE_KEYS order.

    Every value is the same length across profiles so a test can overwrite one
    field's token span with a constant and simulate a collapsed decoder.
    """
    return {
        "email": f"user{index:02d}@mail.com",
        "first_name": f"Ada{index:02d}",
        "phone_number": f"+1-555-01{index:02d}",
        "date_of_birth": f"1980-01-{10 + index:02d}",
    }


def _collapse_predictions(rows, columns, field, routes):
    """Make every row predict the first row's value for one field."""
    field_id = PROFILE_KEYS.index(field)
    span = [
        index
        for index, (role, identifier) in enumerate(
            zip(rows[0]["roles"], rows[0]["field_ids"], strict=True)
        )
        if role == 2 and identifier == field_id
    ]
    frozen = [rows[0]["input_ids"][index] for index in span]
    for position in range(len(rows) * len(routes)):
        predicted = list(columns["predicted_ids"][position])
        for index, token in zip(span, frozen, strict=True):
            predicted[index] = token
        columns["predicted_ids"][position] = predicted


def _write_identifier_artifacts(run_dir, tokenizer, *, profiles=6, collapse=None):
    """Publish a decode bundle whose profiles state scored identifier fields."""
    rows = [_annotate(tokenizer, _identifier_profile(index)) for index in range(profiles)]
    routes = ["posterior_mean", "shuffled_posterior_mean"]
    spec = decode_spec(profiles=profiles, routes=routes, cohort=None)
    spec_id = artifacts.decode_spec_id(spec)
    columns = route_columns(rows, routes, tokenizer, corrupt_route=False)
    if collapse is not None:
        _collapse_predictions(rows, columns, collapse, routes)
    publish_shard(
        artifacts.decode_dir(run_dir, spec_id),
        spec,
        spec_id,
        rank=0,
        start=0,
        stop=profiles,
        routes=columns,
        posterior=posterior_columns(profiles),
    )
    return routes, rows


def _inventory(path, fields, templates):
    """A hand-written stand-in for a mined inventory."""
    path.write_text(
        json.dumps(
            {
                "schema": "10m-profiles-v1",
                "rows_scanned": 1,
                "source_sha256": "0" * 64,
                "fields": {
                    name: {
                        "global": dict.fromkeys(templates.get(name, ()), 1),
                        "relaxed": dict.fromkeys(templates.get(name, ()), 1),
                        "by_region": {},
                    }
                    for name in fields
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_shard_bounds_partitions_every_row_exactly_once():
    for total in (0, 1, 7, 129_362):
        for world_size in (1, 2, 3, 8):
            bounds = [shard_bounds(total, rank, world_size) for rank in range(world_size)]
            assert bounds[0][0] == 0
            assert bounds[-1][1] == total
            for (_, stop), (start, _) in zip(bounds, bounds[1:]):
                assert stop == start
            sizes = [stop - start for start, stop in bounds]
            assert sum(sizes) == total
            assert max(sizes) - min(sizes) <= 1


def test_batch_spans_never_end_with_a_singleton():
    for count in range(2, 40):
        for batch_size in (2, 3, 8):
            spans = _batch_spans(count, batch_size)
            assert spans[0][0] == 0
            assert spans[-1][1] == count
            for (_, stop), (start, _) in zip(spans, spans[1:]):
                assert stop == start
            # A one-row batch would make the roll-by-one control decode a
            # profile from its own latent.
            assert all(stop - start > 1 for start, stop in spans)


def _decode_config(**overrides):
    base = {
        "output_dir": "outputs/unit_test/reconstruction_eval",
        "num_profiles": 10,
        "batch_size": 4,
        "dataloader_num_workers": 0,
        "seed": 91731,
        "posterior_draws": 2,
        "shuffled_control": True,
        "conditioning_cohort_size": 32,
    }
    return {
        "evaluation": {
            "target_ckpt_path": "outputs/unit_test/model.pth",
            "reconstruction": {**base, **overrides},
        }
    }


def test_decode_options_reject_a_degenerate_shuffled_control():
    from src.edit_regen.evaluation.profile_reconstruction.decode import DecodeOptions

    with pytest.raises(ValueError, match="batch_size of at least 2"):
        DecodeOptions.from_config(
            _decode_config(batch_size=1), shard_rank=0, shard_count=1
        )
    # Without the control a single-row batch is well defined.
    options = DecodeOptions.from_config(
        _decode_config(batch_size=1, shuffled_control=False),
        shard_rank=0,
        shard_count=1,
    )
    assert options.batch_size == 1


def test_decode_options_validate_shards_and_cohort_size():
    from src.edit_regen.evaluation.profile_reconstruction.decode import DecodeOptions

    with pytest.raises(ValueError, match=r"\[0, shard_count\)"):
        DecodeOptions.from_config(_decode_config(), shard_rank=2, shard_count=2)
    with pytest.raises(ValueError, match="num_profiles must be positive"):
        DecodeOptions.from_config(
            _decode_config(num_profiles=0), shard_rank=0, shard_count=1
        )
    options = DecodeOptions.from_config(
        _decode_config(num_profiles=None, conditioning_cohort_size=None),
        shard_rank=1,
        shard_count=4,
    )
    assert options.num_profiles is None
    assert options.conditioning_cohort_size is None


def test_route_plan_covers_both_model_families():
    from src.edit_regen.evaluation.profile_reconstruction.decode import (
        DecodeOptions,
        _route_plan,
    )

    options = DecodeOptions.from_config(_decode_config(), shard_rank=0, shard_count=1)
    assert _route_plan(True, options) == [
        ("posterior_mean", -1),
        ("posterior_draw_0", 0),
        ("posterior_draw_1", 1),
        ("shuffled_posterior_mean", -1),
    ]
    assert _route_plan(False, options) == [
        ("deterministic", -1),
        ("shuffled_deterministic", -1),
    ]

    without_control = DecodeOptions.from_config(
        _decode_config(shuffled_control=False), shard_rank=0, shard_count=1
    )
    assert _route_plan(True, without_control) == [
        ("posterior_mean", -1),
        ("posterior_draw_0", 0),
        ("posterior_draw_1", 1),
    ]
    assert _route_plan(False, without_control) == [("deterministic", -1)]


def test_retrieval_probe_skips_a_cohort_it_cannot_form():
    """A missing equal-length cohort must not discard decoded artifacts."""
    from src.edit_regen.evaluation.profile_reconstruction.decode import (
        _retrieval_probe,
    )

    records = [{"input_ids": [1] * (10 + index)} for index in range(8)]

    def fail(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("the probe must not collate an unformable cohort")

    assert (
        _retrieval_probe(None, records, fail, None, 32, variational=True) is None
    )


def test_metrics_phase_tolerates_a_missing_retrieval_probe(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_decode_artifacts(run_dir, tokenizer, retrieval=False)

    metrics_dir = compute_metrics(run_dir, example_count=1)

    assert not (metrics_dir / "retrieval.csv").exists()
    assert (metrics_dir / "route_summary.csv").exists()
    manifest = json.loads(
        (run_dir / artifacts.MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert "retrieval" not in manifest["metrics"]["tables"]


def test_metrics_phase_skips_posterior_tables_for_a_deterministic_run(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_decode_artifacts(run_dir, tokenizer, variational=False)

    metrics_dir = compute_metrics(run_dir, example_count=1)

    assert not (metrics_dir / "posterior_summary.csv").exists()
    assert not (metrics_dir / "posterior_coordinates.csv").exists()
    assert (metrics_dir / "route_summary.csv").exists()


def test_metrics_phase_writes_every_table(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    routes, rows = _write_decode_artifacts(run_dir, tokenizer)

    metrics_dir = compute_metrics(run_dir, example_count=2)

    summary = _read_csv(metrics_dir / "route_summary.csv")
    assert [row["route"] for row in summary] == routes
    perfect, control = summary
    assert float(perfect["overall_accuracy"]) == 1.0
    assert float(perfect["value_accuracy"]) == 1.0
    assert int(perfect["full_exact_count"]) == len(rows)
    # The corrupted control must score strictly worse on value tokens.
    assert float(control["value_accuracy"]) < float(perfect["value_accuracy"])
    assert int(control["full_exact_count"]) == 0

    fields = _read_csv(metrics_dir / "field_accuracy.csv")
    assert len(fields) == len(routes) * len(PROFILE_KEYS)
    assert {row["field"] for row in fields} == set(PROFILE_KEYS)
    populated = {
        row["field"] for row in fields
        if row["route"] == "posterior_mean" and int(row["value_tokens"]) > 0
    }
    assert populated == set(_profile(0))

    validity = _read_csv(metrics_dir / "validity.csv")
    assert {row["flag"] for row in validity}
    parse_valid = {
        row["route"]: float(row["rate"])
        for row in validity
        if row["flag"] == "parse_valid"
    }
    assert parse_valid["posterior_mean"] == 1.0

    per_profile = _read_csv(metrics_dir / "per_profile.csv")
    assert len(per_profile) == len(routes) * len(rows)
    assert {row["source_index"] for row in per_profile} == {
        str(100 + index) for index in range(len(rows))
    }

    examples = _read_csv(metrics_dir / "examples.csv")
    assert len(examples) == len(routes) * 2
    assert all("first_name: Ada" in row["target_text"] for row in examples)

    coordinates = _read_csv(metrics_dir / "posterior_coordinates.csv")
    assert len(coordinates) == LATENT_DIM

    posterior = _read_csv(metrics_dir / "posterior_summary.csv")[0]
    assert int(posterior["profiles"]) == len(rows)
    assert float(posterior["posterior_std_mean"]) == pytest.approx(1.0)

    retrieval = _read_csv(metrics_dir / "retrieval.csv")[0]
    assert float(retrieval["retrieval_accuracy"]) == 1.0
    assert float(retrieval["minimum_margin"]) == pytest.approx(0.9)
    assert retrieval["strict_diagonal"] == "1"


@pytest.mark.parametrize(
    ("value", "strict", "relaxed"),
    [
        ("RWA-7X9Q2L5", "A-DADADAD", "X3-X7"),
        ("GB29 NWBK 6016 1331 9268 19", "AD2 A D4 D4 D4 D2", "X4 X4 X4 X4 X4 X2"),
        ("4895-3700-3279-2142", "D4-D4-D4-D4", "X4-X4-X4-X4"),
        ("07/06/1957", "D2/D2/D4", "X2/X2/X4"),
        ("17 May 1992", "D2 Aa D4", "X2 X3 X4"),
        # Hex is why the relaxed variant exists: which nibbles land on digits is
        # a property of the draw, not of the format.
        ("3f:2a:9c:00:1b:8e", "Da:Da:Da:D2:Da:Da", "X2:X2:X2:X2:X2:X2"),
        ("", "", ""),
    ],
)
def test_value_template_abstracts_classes_and_keeps_separators(value, strict, relaxed):
    assert value_template(value) == strict
    assert value_template(value, relaxed=True) == relaxed


def test_value_template_refuses_to_describe_an_overlong_value():
    # Digits, not letters: letter runs are lengthless now, so only a digit run
    # still shows whether the exact-length boundary is respected.
    assert value_template("9" * 129) == "LONG"
    assert value_template("9" * 128) == "D128"


def test_diversity_table_separates_a_collapsed_field_from_a_varied_one(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    profiles = 6
    _write_identifier_artifacts(
        run_dir, tokenizer, profiles=profiles, collapse="phone_number"
    )

    metrics_dir = compute_metrics(run_dir)

    rows = {
        (row["route"], row["field"]): row
        for row in _read_csv(metrics_dir / "field_diversity.csv")
    }
    # The ground truth varies in every scored field, which is what makes a
    # collapsed prediction legible as a collapse rather than as a flat field.
    assert float(rows[("target", "phone_number")]["distinct_ratio"]) == 1.0
    assert float(rows[("target", "email")]["distinct_ratio"]) == 1.0

    collapsed = rows[("posterior_mean", "phone_number")]
    assert int(collapsed["distinct_values"]) == 1
    assert float(collapsed["distinct_ratio"]) == pytest.approx(1 / profiles)
    assert float(collapsed["top1_share"]) == 1.0
    assert float(collapsed["effective_support"]) == pytest.approx(1.0)

    untouched = rows[("posterior_mean", "email")]
    assert float(untouched["distinct_ratio"]) == 1.0
    assert float(untouched["top1_share"]) == pytest.approx(1 / profiles)
    assert untouched["top1_matches_target_mode"] == "1"


def test_format_tables_score_predictions_against_the_mined_inventory(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_identifier_artifacts(run_dir, tokenizer, profiles=6)
    inventory = _inventory(
        tmp_path / "inventory.json",
        ("email", "phone_number", "date_of_birth"),
        {
            "email": ("aD2@a.a",),
            "phone_number": ("+D-D3-D4",),
            "date_of_birth": ("D4-D2-D2",),
        },
    )

    metrics_dir = compute_metrics(run_dir, format_inventory=inventory)

    rows = {
        (row["route"], row["field"]): row
        for row in _read_csv(metrics_dir / "field_format.csv")
    }
    # The target rate is the inventory's coverage ceiling: a predicted rate is
    # only readable as model error once this row shows the templates were there.
    for field in ("email", "phone_number", "date_of_birth"):
        assert float(rows[("target", field)]["template_match_rate"]) == 1.0
        assert float(rows[("target", field)]["exact_value_match_rate"]) == 1.0
        assert float(rows[("target", field)]["template_unseen_mass"]) == 0.0
    # Predictions here are copies of the targets, so they inherit that ceiling.
    assert float(rows[("posterior_mean", "email")]["template_match_rate"]) == 1.0
    assert float(rows[("posterior_mean", "email")]["exact_value_match_rate"]) == 1.0

    listing = _read_csv(metrics_dir / "field_format_templates.csv")
    top = [
        row
        for row in listing
        if row["route"] == "target" and row["field"] == "date_of_birth"
    ]
    assert [row["template"] for row in top] == ["D4-D2-D2"]
    assert float(top[0]["share"]) == 1.0


def test_inventory_scorer_unions_several_inventories(tmp_path):
    from src.edit_regen.evaluation.profile_reconstruction.formats import (
        InventoryScorer,
    )

    ours = _inventory(tmp_path / "ours.json", ("email", "postcode"), {"postcode": ("D5",)})
    mockaroo = _inventory(
        tmp_path / "mockaroo.json", ("email", "postcode"), {"postcode": ("AD2",)}
    )

    scorer = InventoryScorer.load(ours, mockaroo, required_fields=("postcode",))

    assert scorer.template_seen("postcode", "12345")
    assert scorer.template_seen("postcode", "AB12")
    assert not scorer.template_seen("postcode", "1")
    assert scorer.rows_scanned == 2 * InventoryScorer.load(ours).rows_scanned
    with pytest.raises(ValueError, match="phone_number"):
        InventoryScorer.load(ours, mockaroo, required_fields=("phone_number",))


def test_format_tables_are_absent_without_an_inventory(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_identifier_artifacts(run_dir, tokenizer, profiles=4)

    metrics_dir = compute_metrics(run_dir)

    assert (metrics_dir / "field_diversity.csv").exists()
    assert not (metrics_dir / "field_format.csv").exists()
    assert not (metrics_dir / "field_format_templates.csv").exists()
    tables = json.loads(
        (run_dir / artifacts.MANIFEST_FILENAME).read_text(encoding="utf-8")
    )["metrics"]["tables"]
    assert "field_diversity" in tables
    assert "field_format" not in tables


def test_metrics_phase_refuses_an_inventory_missing_a_scored_field(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_identifier_artifacts(run_dir, tokenizer, profiles=4)
    inventory = _inventory(tmp_path / "inventory.json", ("email",), {})

    with pytest.raises(ValueError, match="phone_number"):
        compute_metrics(run_dir, format_inventory=inventory)


def test_metrics_phase_installs_instructions_and_merges_the_manifest(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_decode_artifacts(run_dir, tokenizer)

    compute_metrics(run_dir, example_count=1)

    instructions = run_dir / artifacts.INSTRUCTIONS_FILENAME
    assert "route_summary.csv" in instructions.read_text(encoding="utf-8")

    manifest = json.loads(
        (run_dir / artifacts.MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert manifest["experiment_name"] == "unit_test_run"
    assert manifest["metrics"]["routes"] == [
        "posterior_mean",
        "shuffled_posterior_mean",
    ]
    assert manifest["integrity"]["verified"] is True
    assert manifest["integrity"]["ranks"] == 1
    assert "posterior_summary" in manifest["metrics"]["tables"]
    # A merged manifest must not leak per-shard keys.
    assert "shard_rank" not in manifest


def test_metrics_phase_reports_a_missing_decode_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="shard manifests"):
        compute_metrics(tmp_path / "absent")


def test_shard_writer_promotes_atomically(tmp_path):
    path = tmp_path / "decode" / "routes-shard-000.arrow"
    schema = pa.schema([pa.field("row", pa.uint32(), nullable=False)])
    writer = artifacts.ShardWriter(path, schema)
    writer.write({"row": [1, 2, 3]})
    assert not path.exists()
    writer.close()
    assert path.exists()
    assert writer.rows == 3


def test_shard_writer_discards_a_failed_shard(tmp_path):
    path = tmp_path / "decode" / "routes-shard-000.arrow"
    schema = pa.schema([pa.field("row", pa.uint32(), nullable=False)])
    with pytest.raises(RuntimeError):
        with artifacts.ShardWriter(path, schema) as writer:
            writer.write({"row": [1]})
            raise RuntimeError("worker died")
    assert not path.exists()
    assert not list((tmp_path / "decode").glob("*.partial"))


def test_shard_writer_rejects_a_missing_column(tmp_path):
    schema = artifacts.routes_schema()
    with pytest.raises(KeyError, match="missing"):
        with artifacts.ShardWriter(tmp_path / "s.arrow", schema) as writer:
            writer.write({"global_row": [0]})


def test_metrics_phase_rereads_the_shards_instead_of_a_stale_manifest(tmp_path):
    """A run manifest is derived output; it must never become the authority.

    The manifest used to be trusted whenever it existed, so every metrics run
    after the first inherited whatever the first one recorded — including a
    decode that had since been replaced under the same directory.
    """
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    routes, _ = _write_decode_artifacts(run_dir, tokenizer)
    compute_metrics(run_dir, example_count=1)

    manifest_path = run_dir / artifacts.MANIFEST_FILENAME
    stale = json.loads(manifest_path.read_text(encoding="utf-8"))
    stale["routes"] = ["a_route_that_was_never_decoded"]
    stale["experiment_name"] = "some_other_run"
    artifacts.write_json(manifest_path, stale)

    compute_metrics(run_dir, example_count=1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["routes"] == routes
    assert manifest["experiment_name"] == "unit_test_run"


def test_metrics_phase_refuses_to_bury_another_attempts_report(tmp_path):
    tokenizer = _tokenizer()
    run_dir = tmp_path / "reconstruction_eval"
    _write_decode_artifacts(run_dir, tokenizer)
    compute_metrics(run_dir, example_count=1)

    manifest_path = run_dir / artifacts.MANIFEST_FILENAME
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts.write_json(manifest_path, {**existing, "decode_spec_id": "f" * 64})

    with pytest.raises(ValueError, match="Pass --force"):
        compute_metrics(run_dir, example_count=1)

    metrics_dir = compute_metrics(run_dir, example_count=1, force=True)
    assert (metrics_dir / "route_summary.csv").exists()


def test_latent_topology_comes_from_the_model_not_the_first_batch(tmp_path):
    """Reading it off a batch makes an empty shard publish a foreign topology."""
    from src.edit_regen.evaluation.profile_reconstruction.decode import (
        _latent_topology,
    )

    class _Posterior:
        output_dim = 8

    class _Model:
        output_slots = 2
        posterior = _Posterior()

    assert _latent_topology(_Model(), True) == (2, 8)
    assert _latent_topology(_Model(), False) == (0, 0)

    class _Untyped:
        pass

    with pytest.raises(ValueError, match="latent geometry"):
        _latent_topology(_Untyped(), True)


@pytest.mark.parametrize(
    "overrides, shard_rank, reason",
    [
        ({"conditioning_cohort_size": None}, 0, "disabled"),
        ({}, 1, "not_rank_zero"),
    ],
)
def test_retrieval_absence_records_its_reason(overrides, shard_rank, reason):
    """The merge can only demand a retrieval shard if absence is explained."""
    from src.edit_regen.evaluation.profile_reconstruction.decode import (
        DecodeOptions,
        _decode_retrieval,
    )

    options = DecodeOptions.from_config(
        _decode_config(**overrides), shard_rank=shard_rank, shard_count=2
    )

    def fail(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("an unrequested probe must not run")

    record = _decode_retrieval(
        None, None, [], fail, None, options, variational=True
    )

    assert record == {
        "expected": False,
        "reason": reason,
        "file": None,
        "cohort_size": 0,
    }


def test_an_unformable_retrieval_cohort_is_recorded_not_published():
    """A control that cannot be formed must not discard the decoded artifacts."""
    from src.edit_regen.evaluation.profile_reconstruction.decode import (
        DecodeOptions,
        _decode_retrieval,
    )

    options = DecodeOptions.from_config(_decode_config(), shard_rank=0, shard_count=1)
    records = [{"input_ids": [1] * (10 + index)} for index in range(8)]

    def fail(*args, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError("the probe must not collate an unformable cohort")

    record = _decode_retrieval(
        None, None, records, fail, None, options, variational=True
    )

    assert record["expected"] is False
    assert record["reason"] == "no_equal_length_cohort"
