"""Shard reconciliation for the profile-reconstruction decode directory.

Decode shards are written by independent jobs into a directory whose name is
derived from the decode spec, and each rank publishes its own manifest last.
The merge is the only place that sees the whole run, so it is the only place
that can notice a rank that never finished, a file left behind by an earlier
attempt, or bytes that changed after they were declared. Every case here must
fail closed rather than hand a partial cohort to the metrics phase.

These tests need no tokenizer and no model: the merge reconciles identities, and
never looks inside a row.
"""

import json

import pytest

from src.edit_regen.evaluation.profile_reconstruction import artifacts


def _spec(*, profiles=8, shard_count=2, variational=True, cohort=3):
    return {
        "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
        "experiment_name": "unit_test_run",
        "checkpoint_sha256": "0" * 64,
        "cache_manifest_sha256": "1" * 64,
        "profile_keys": ["age", "first_name"],
        "routes": ["posterior_mean", "shuffled_posterior_mean"],
        "variational": variational,
        "latent_dim": 4,
        "latent_slots": 1,
        "latent_width": 4,
        "encoder_output_slots": 1,
        "seed": 91731,
        "requested_profiles": profiles,
        "heldout_split_rows": profiles,
        "total_profiles": profiles,
        "shard_count": shard_count,
        "batch_size": 2,
        "conditioning_cohort_size": cohort,
        "decoder_tokenizer": {"repository": "Qwen/Qwen3-0.6B", "revision": "abc"},
        "eval_tasks": ["privasis_zero_profile_pairs_validation"],
    }


def _routes_columns(start, stop, routes):
    columns = {name: [] for name in artifacts.routes_schema().names}
    for route in routes:
        for row in range(start, stop):
            columns["global_row"].append(row)
            columns["source_index"].append(100 + row)
            columns["source_id"].append(f"row-{row}")
            columns["route"].append(route)
            columns["draw_index"].append(-1)
            columns["length"].append(2)
            columns["target_ids"].append([11, 12])
            columns["predicted_ids"].append([11, 12])
            columns["profile_token_roles"].append([1, 2])
            columns["profile_field_ids"].append([0, 0])
            columns["token_ce_sum"].append(1.0)
            columns["token_count"].append(2)
    return columns


def _posterior_columns(start, stop):
    count = stop - start
    return {
        "global_row": list(range(start, stop)),
        "source_index": [100 + row for row in range(start, stop)],
        "posterior_mean": [[0.5] * 4] * count,
        "posterior_log_variance": [[0.0] * 4] * count,
    }


def _retrieval_columns(size):
    return {
        "row": list(range(size)),
        "source_index": [100 + row for row in range(size)],
        "value_cross_entropy": [[0.1] * size for _ in range(size)],
    }


def _publish(
    decode_dir,
    spec,
    spec_id,
    *,
    rank,
    start,
    stop,
    retrieval=None,
    posterior=True,
    manifest_overrides=None,
):
    """Publish one rank the way the decode phase does, then apply any tampering."""
    with artifacts.decode_bundle(decode_dir, rank) as bundle:
        with bundle.shard_writer(
            artifacts.shard_name(artifacts.KIND_ROUTES, rank),
            artifacts.routes_schema(),
        ) as writer:
            writer.write(_routes_columns(start, stop, spec["routes"]))
        if spec["variational"] and posterior:
            with bundle.shard_writer(
                artifacts.shard_name(artifacts.KIND_POSTERIOR, rank),
                artifacts.posterior_schema(),
            ) as writer:
                writer.write(_posterior_columns(start, stop))
        if retrieval is not None:
            with bundle.shard_writer(
                artifacts.shard_name(artifacts.KIND_RETRIEVAL, rank),
                artifacts.retrieval_schema(),
            ) as writer:
                writer.write(_retrieval_columns(retrieval))
        record = (
            {
                "expected": True,
                "reason": "written",
                "file": artifacts.shard_name(artifacts.KIND_RETRIEVAL, rank),
                "cohort_size": retrieval,
            }
            if retrieval is not None
            else {
                "expected": False,
                "reason": "disabled",
                "file": None,
                "cohort_size": 0,
            }
        )
        manifest = {
            **spec,
            "decode_spec_id": spec_id,
            "checkpoint_path": "outputs/unit_test/model.pth",
            "git_commit": "cafe",
            "shard_rank": rank,
            "shard_start": start,
            "shard_stop": stop,
            "profiles": stop - start,
            "retrieval": record,
            "retrieval_cohort_size": record["cohort_size"],
            "slurm_job_id": str(1000 + rank),
            "maximum_gpu_memory_mib": 1.0,
            "decode_seconds": 1.0 + rank,
            **(manifest_overrides or {}),
        }
        bundle.commit(manifest, completion_name=artifacts.manifest_name(rank))


def _complete_run(tmp_path, **spec_overrides):
    """Publish a healthy two-rank decode and return its directory."""
    spec = _spec(**spec_overrides)
    spec_id = artifacts.decode_spec_id(spec)
    run_dir = tmp_path / "reconstruction_eval"
    decode_dir = artifacts.decode_dir(run_dir, spec_id)
    total = spec["total_profiles"]
    count = spec["shard_count"]
    for rank in range(count):
        start, stop = artifacts.shard_bounds(total, rank, count)
        _publish(
            decode_dir,
            spec,
            spec_id,
            rank=rank,
            start=start,
            stop=stop,
            retrieval=spec["conditioning_cohort_size"] if rank == 0 else None,
        )
    return run_dir, decode_dir, spec, spec_id


def _edit_manifest(decode_dir, rank, **changes):
    path = artifacts.shard_manifest_path(decode_dir, rank)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(changes)
    artifacts.write_json(path, payload)
    return payload


def test_a_complete_run_merges_and_reports_verified_integrity(tmp_path):
    _, decode_dir, spec, spec_id = _complete_run(tmp_path)

    merged = artifacts.merge_shard_manifests(decode_dir)

    assert merged["decode_spec_id"] == spec_id
    assert merged["profiles"] == spec["total_profiles"]
    assert merged["shard_bounds"] == [[0, 4], [4, 8]]
    assert merged["integrity"] == {
        "verified": True,
        "ranks": 2,
        "profiles": 8,
        "files": merged["integrity"]["files"],
    }
    assert [entry["name"] for entry in merged["integrity"]["files"]] == [
        "posterior-shard-000.arrow",
        "posterior-shard-001.arrow",
        "retrieval-shard-000.arrow",
        "routes-shard-000.arrow",
        "routes-shard-001.arrow",
    ]
    # Per-shard facts must not masquerade as run-wide ones.
    assert "shard_rank" not in merged
    assert merged["slurm_job_ids"] == ["1000", "1001"]
    assert merged["decode_seconds"] == 2.0


def test_a_missing_rank_is_not_replaced_by_the_ranks_that_finished(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    artifacts.shard_manifest_path(decode_dir, 1).unlink()
    (decode_dir / "routes-shard-001.arrow").unlink()
    (decode_dir / "posterior-shard-001.arrow").unlink()

    with pytest.raises(ValueError, match=r"missing \[1\]"):
        artifacts.merge_shard_manifests(decode_dir)


def test_an_out_of_range_rank_cannot_stand_in_for_a_missing_one(tmp_path):
    """The count of manifests is not evidence that the right ranks are present."""
    _, decode_dir, spec, spec_id = _complete_run(tmp_path)
    for name in ("manifest-shard-001.json", "routes-shard-001.arrow",
                 "posterior-shard-001.arrow"):
        (decode_dir / name).unlink()
    _publish(decode_dir, spec, spec_id, rank=2, start=4, stop=8)

    with pytest.raises(ValueError, match=r"unexpected \[2\]"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_manifest_whose_payload_rank_differs_from_its_name_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    _edit_manifest(decode_dir, 1, shard_rank=0)

    with pytest.raises(ValueError, match="filename and payload must name the same"):
        artifacts.merge_shard_manifests(decode_dir)


@pytest.mark.parametrize(
    "key, value",
    [
        ("checkpoint_sha256", "2" * 64),
        ("decode_spec_id", "f" * 64),
        ("git_commit", "beef"),
        ("eval_tasks", ["some_other_task"]),
        ("decoder_tokenizer", {"repository": "Qwen/Qwen3-4B", "revision": "abc"}),
        ("cache_manifest_sha256", "3" * 64),
        ("batch_size", 8),
    ],
)
def test_shards_that_disagree_on_what_they_evaluated_are_rejected(
    tmp_path, key, value
):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    _edit_manifest(decode_dir, 1, **{key: value})

    with pytest.raises(ValueError, match=f"disagree on {[key]}".replace("[", r"\[")):
        artifacts.merge_shard_manifests(decode_dir)


@pytest.mark.parametrize(
    "overrides",
    [
        {"shard_start": 3, "shard_stop": 8, "profiles": 5},   # overlaps rank 0
        {"shard_start": 5, "shard_stop": 8, "profiles": 3},   # leaves a gap
        {"shard_start": 4, "shard_stop": 7, "profiles": 3},   # drops the last row
    ],
)
def test_shard_bounds_that_do_not_partition_the_cohort_are_rejected(
    tmp_path, overrides
):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    _edit_manifest(decode_dir, 1, **overrides)

    with pytest.raises(ValueError, match="shard 1"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_shard_that_miscounts_its_own_rows_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    _edit_manifest(decode_dir, 1, profiles=3)

    with pytest.raises(ValueError, match="shard 1 reports 3 profiles"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_superseded_schema_version_is_rejected_rather_than_read(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    _edit_manifest(decode_dir, 0, artifact_schema_version=1)

    with pytest.raises(ValueError, match="artifact schema version 1"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_shard_whose_bytes_changed_after_publication_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    path = decode_dir / "routes-shard-001.arrow"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="hashes to"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_shard_that_grew_after_publication_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    path = decode_dir / "routes-shard-001.arrow"
    path.write_bytes(path.read_bytes() + b"\0")

    with pytest.raises(ValueError, match="bytes, the manifest declares"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_declared_row_count_that_the_shard_does_not_hold_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    payload = json.loads(
        artifacts.shard_manifest_path(decode_dir, 1).read_text(encoding="utf-8")
    )
    files = [
        {**entry, "rows": entry["rows"] + 1}
        if entry["name"].startswith("routes-")
        else entry
        for entry in payload["files"]
    ]
    _edit_manifest(decode_dir, 1, files=files)

    with pytest.raises(ValueError, match="rows, the manifest declares"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_declared_file_that_is_missing_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    (decode_dir / "posterior-shard-001.arrow").unlink()

    with pytest.raises(FileNotFoundError, match="missing from"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_stale_file_no_shard_declares_is_rejected(tmp_path):
    """A leftover from an earlier attempt must not be readable as this one's."""
    _, decode_dir, _, _ = _complete_run(tmp_path)
    (decode_dir / "routes-shard-007.arrow").write_bytes(b"stale")

    with pytest.raises(ValueError, match="no shard manifest declares"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_leftover_partial_file_is_rejected(tmp_path):
    _, decode_dir, _, _ = _complete_run(tmp_path)
    (decode_dir / "routes-shard-000.arrow.partial").write_bytes(b"half")

    with pytest.raises(ValueError, match="no shard manifest declares"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_variational_shard_without_its_posterior_is_rejected(tmp_path):
    spec = _spec(shard_count=1, profiles=4)
    spec_id = artifacts.decode_spec_id(spec)
    decode_dir = artifacts.decode_dir(tmp_path / "reconstruction_eval", spec_id)
    _publish(decode_dir, spec, spec_id, rank=0, start=0, stop=4, posterior=False)

    with pytest.raises(ValueError, match="shard 0 declares"):
        artifacts.merge_shard_manifests(decode_dir)


def test_a_retrieval_shard_claimed_by_a_worker_rank_is_rejected(tmp_path):
    """Only rank 0 forms the probe cohort, so only rank 0 may publish one."""
    _, decode_dir, spec, spec_id = _complete_run(tmp_path)
    for name in ("manifest-shard-001.json", "routes-shard-001.arrow",
                 "posterior-shard-001.arrow"):
        (decode_dir / name).unlink()
    _publish(decode_dir, spec, spec_id, rank=1, start=4, stop=8, retrieval=3)

    with pytest.raises(ValueError, match="only rank 0 runs"):
        artifacts.merge_shard_manifests(decode_dir)


def test_an_absent_retrieval_probe_is_recorded_rather_than_inferred(tmp_path):
    """"No file" must distinguish "disabled" from "rank 0 never ran"."""
    _, decode_dir, _, _ = _complete_run(tmp_path, cohort=None)

    merged = artifacts.merge_shard_manifests(decode_dir)

    assert merged["retrieval"]["expected"] is False
    assert merged["retrieval"]["reason"] == "disabled"
    assert not artifacts.manifest_has_kind(merged, artifacts.KIND_RETRIEVAL)


def test_two_attempts_never_share_a_directory(tmp_path):
    """Changing any scientific input must move the whole bundle elsewhere."""
    first = _spec()
    second = _spec()
    second["seed"] = first["seed"] + 1
    assert artifacts.decode_spec_id(first) != artifacts.decode_spec_id(second)

    run_dir = tmp_path / "reconstruction_eval"
    assert artifacts.decode_dir(run_dir, artifacts.decode_spec_id(first)) != (
        artifacts.decode_dir(run_dir, artifacts.decode_spec_id(second))
    )


def test_the_spec_digest_ignores_how_the_run_was_sharded(tmp_path):
    """Ranks launched separately must derive one directory without agreeing."""
    spec = _spec()
    reordered = dict(reversed(list(spec.items())))
    assert artifacts.decode_spec_id(reordered) == artifacts.decode_spec_id(spec)

    with pytest.raises(KeyError, match="missing"):
        artifacts.decode_spec_id({key: spec[key] for key in list(spec)[:5]})


def test_resolving_a_run_with_two_attempts_asks_which_one(tmp_path):
    run_dir, _, _, _ = _complete_run(tmp_path)
    other = _spec()
    other["seed"] = 12345
    other_id = artifacts.decode_spec_id(other)
    other_dir = artifacts.decode_dir(run_dir, other_id)
    total, count = other["total_profiles"], other["shard_count"]
    for rank in range(count):
        start, stop = artifacts.shard_bounds(total, rank, count)
        _publish(other_dir, other, other_id, rank=rank, start=start, stop=stop)

    with pytest.raises(ValueError, match="2 decode attempts"):
        artifacts.resolve_decode_dir(run_dir)

    assert artifacts.resolve_decode_dir(run_dir, spec_id=other_id) == other_dir


def test_resolving_the_superseded_layout_says_to_re_run(tmp_path):
    run_dir = tmp_path / "reconstruction_eval"
    artifacts.write_json(
        artifacts.decode_root(run_dir) / "manifest-shard-000.json", {"shard_rank": 0}
    )

    with pytest.raises(ValueError, match="superseded v1 artifact layout"):
        artifacts.resolve_decode_dir(run_dir)


def test_resolving_a_directory_that_was_never_decoded_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="shard manifests"):
        artifacts.resolve_decode_dir(tmp_path / "absent")
