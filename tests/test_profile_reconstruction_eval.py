"""End-to-end tests for the two-phase profile-reconstruction evaluation.

The decode phase needs a GPU under Slurm, so these tests build its Arrow
artifacts directly and exercise the CPU metrics phase against them.
"""

import csv
import json

import pyarrow as pa
import pytest

from src.edit_regen.data.contracts import PROFILE_KEYS
from src.edit_regen.data.profiles.reconstruction import format_profile
from src.edit_regen.evaluation.profile_reconstruction import artifacts
from src.edit_regen.evaluation.profile_reconstruction.decode import (
    _batch_spans,
    shard_bounds,
)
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
    """Tokenize one profile and label each token's role and field."""
    text = format_profile(values)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    roles: list[int] = []
    field_ids: list[int] = []
    # Rebuild the character spans of each `key: value` pair to label tokens.
    spans: list[tuple[int, int, int, int]] = []
    cursor = 0
    for key, value in values.items():
        field = PROFILE_KEYS.index(key)
        spans.append((cursor, cursor + len(key), 1, field))
        cursor += len(key) + 2
        spans.append((cursor, cursor + len(value), 2, field))
        cursor += len(value) + 2
    for start, stop in offsets:
        role, field = 0, -1
        for span_start, span_stop, span_role, span_field in spans:
            if start >= span_start and stop <= span_stop and stop > start:
                role, field = span_role, span_field
                break
        roles.append(role)
        field_ids.append(field)
    token_ids.append(int(tokenizer.eos_token_id))
    roles.append(0)
    field_ids.append(-1)
    return {"input_ids": token_ids, "roles": roles, "field_ids": field_ids}


def _write_decode_artifacts(run_dir, tokenizer, *, profiles=4, corrupt_route=True):
    """Build a routes shard, a posterior shard, and a retrieval shard."""
    rows = [_annotate(tokenizer, _profile(index)) for index in range(profiles)]
    routes = ["posterior_mean", "shuffled_posterior_mean"]
    columns: dict[str, list] = {name: [] for name in artifacts.routes_schema().names}
    for route in routes:
        for index, row in enumerate(rows):
            predicted = list(row["input_ids"])
            if route == "shuffled_posterior_mean" and corrupt_route:
                # Break the first value token so the control scores worse.
                predicted[row["roles"].index(2)] = int(tokenizer.eos_token_id)
            columns["global_row"].append(index)
            columns["source_index"].append(100 + index)
            columns["source_id"].append(f"row-{index}")
            columns["route"].append(route)
            columns["draw_index"].append(-1)
            columns["length"].append(len(row["input_ids"]))
            columns["target_ids"].append(row["input_ids"])
            columns["predicted_ids"].append(predicted)
            columns["profile_token_roles"].append(row["roles"])
            columns["profile_field_ids"].append(row["field_ids"])
            columns["token_ce_sum"].append(0.5 * len(row["input_ids"]))
            columns["token_count"].append(len(row["input_ids"]))
    with artifacts.ShardWriter(
        artifacts.shard_path(run_dir, "routes", 0), artifacts.routes_schema()
    ) as writer:
        writer.write(columns)

    with artifacts.ShardWriter(
        artifacts.shard_path(run_dir, "posterior", 0), artifacts.posterior_schema()
    ) as writer:
        writer.write(
            {
                "global_row": list(range(profiles)),
                "source_index": [100 + index for index in range(profiles)],
                "posterior_mean": [
                    [0.1 * (index + 1)] * LATENT_DIM for index in range(profiles)
                ],
                "posterior_log_variance": [[0.0] * LATENT_DIM] * profiles,
            }
        )

    size = 3
    with artifacts.ShardWriter(
        artifacts.shard_path(run_dir, "retrieval", 0), artifacts.retrieval_schema()
    ) as writer:
        writer.write(
            {
                "row": list(range(size)),
                "source_index": [100 + index for index in range(size)],
                # Diagonal is strictly lowest, so retrieval is perfect.
                "value_cross_entropy": [
                    [0.1 if row == column else 1.0 for column in range(size)]
                    for row in range(size)
                ],
            }
        )

    artifacts.write_json(
        artifacts.shard_manifest_path(run_dir, 0),
        {
            "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
            "experiment_name": "unit_test_run",
            "checkpoint_path": "outputs/unit_test/model.pth",
            "checkpoint_sha256": "0" * 64,
            "cache_manifest_sha256": "1" * 64,
            "routes": routes,
            "variational": True,
            "latent_dim": LATENT_DIM,
            "latent_slots": 1,
            "latent_width": LATENT_DIM,
            "seed": 91731,
            "requested_profiles": profiles,
            "heldout_split_rows": profiles,
            "profiles": profiles,
            "shard_rank": 0,
            "shard_count": 1,
            "shard_start": 0,
            "shard_stop": profiles,
            "batch_size": 2,
            "conditioning_cohort_size": size,
            "decoder_tokenizer": {"repository": TOKENIZER, "revision": REVISION},
            "eval_tasks": ["privasis_zero_profile_pairs_validation"],
            "git_commit": None,
            "slurm_job_id": "1",
            "maximum_gpu_memory_mib": 0.0,
            "decode_seconds": 1.0,
        },
    )
    return routes, rows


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
        "target_ckpt_path": "outputs/unit_test/model.pth",
        "num_profiles": 10,
        "batch_size": 4,
        "dataloader_num_workers": 0,
        "seed": 91731,
        "posterior_draws": 2,
        "shuffled_control": True,
        "conditioning_cohort_size": 32,
        "example_count": 4,
    }
    return {"reconstruction_eval": {**base, **overrides}}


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
    _write_decode_artifacts(run_dir, tokenizer)
    artifacts.shard_path(run_dir, "retrieval", 0).unlink()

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
    _write_decode_artifacts(run_dir, tokenizer)
    artifacts.shard_path(run_dir, "posterior", 0).unlink()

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
    assert "posterior_summary" in manifest["metrics"]["tables"]
    # A merged manifest must not leak per-shard keys.
    assert "shard_rank" not in manifest


def test_metrics_phase_reports_a_missing_decode_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="shard manifests"):
        compute_metrics(tmp_path / "absent")


def test_manifest_merge_rejects_divergent_shards(tmp_path):
    run_dir = tmp_path / "reconstruction_eval"
    base = {
        "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
        "experiment_name": "run",
        "checkpoint_path": "a",
        "checkpoint_sha256": "0" * 64,
        "cache_manifest_sha256": "1" * 64,
        "routes": ["posterior_mean"],
        "seed": 1,
        "latent_dim": 4,
        "latent_slots": 1,
        "latent_width": 4,
        "variational": True,
        "shard_count": 2,
        "profiles": 2,
        "decode_seconds": 1.0,
    }
    artifacts.write_json(artifacts.shard_manifest_path(run_dir, 0), base)
    artifacts.write_json(
        artifacts.shard_manifest_path(run_dir, 1),
        {**base, "checkpoint_sha256": "2" * 64},
    )
    with pytest.raises(ValueError, match="disagree on"):
        artifacts.merge_shard_manifests(run_dir)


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
