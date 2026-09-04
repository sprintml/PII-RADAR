import csv
import json

import pytest
import torch

from src.edit_regen.evaluation.regen import artifacts
from src.edit_regen.evaluation.regen.accumulators import (
    CopyEditMetrics,
    ProfileConditionedMetrics,
)
from src.edit_regen.evaluation.regen.metrics import compute_metrics
from src.edit_regen.evaluation.regen.records import (
    per_record_rows,
    record_identifiers,
)
from src.edit_regen.evaluation.regen.writer import RecordWriter


def _random_batch(generator, *, rows=5, width=11, types=("EMAIL", "NAME")):
    """Build masks with the shape invariants the evaluation loops guarantee."""
    edit_masks = {
        pii_type: torch.rand(rows, width, generator=generator) < 0.2
        for pii_type in types
    }
    edit_mask = torch.zeros(rows, width, dtype=torch.bool)
    for mask in edit_masks.values():
        edit_mask |= mask
    valid = torch.rand(rows, width, generator=generator) < 0.9
    valid |= edit_mask
    copy_mask = valid & ~edit_mask
    predicted_copy = torch.rand(rows, width, generator=generator) < 0.5
    replacement_correct = (torch.rand(rows, width, generator=generator) < 0.4) & valid
    return {
        "predicted_copy": predicted_copy,
        "copy_mask": copy_mask,
        "edit_mask": edit_mask,
        "pii_type_masks": edit_masks,
        "replacement_correct": replacement_correct,
    }


@pytest.mark.parametrize("conditioned", [False, True])
def test_per_record_rows_sum_to_the_batch_accumulator(conditioned):
    """The artifact must reproduce the JSON totals by construction."""
    generator = torch.Generator().manual_seed(20260903)
    metrics = CopyEditMetrics()
    totals = {}
    type_totals = {}
    records = 0
    for batch_index in range(4):
        batch = _random_batch(generator)
        replacement_correct = batch["replacement_correct"] if conditioned else None
        metrics.update(
            predicted_copy=batch["predicted_copy"],
            copy_mask=batch["copy_mask"],
            edit_mask=batch["edit_mask"],
            pii_type_masks=batch["pii_type_masks"],
            replacement_correct=replacement_correct,
        )
        rows = per_record_rows(
            route=artifacts.ROUTE_MATCHED,
            global_rows=range(batch_index * 5, batch_index * 5 + 5),
            record_ids=[f"r{batch_index}-{index}" for index in range(5)],
            predicted_copy=batch["predicted_copy"],
            copy_mask=batch["copy_mask"],
            edit_mask=batch["edit_mask"],
            pii_type_masks=batch["pii_type_masks"],
            replacement_correct=replacement_correct,
        )
        assert len(rows) == 5
        records += len(rows)
        for row in rows:
            for key in (
                "true_positives",
                "true_negatives",
                "false_positives",
                "false_negatives",
            ):
                totals[key] = totals.get(key, 0) + row[key]
            # valid_tokens is the self-check that catches a mask bug.
            assert row["valid_tokens"] == (
                row["true_positives"]
                + row["true_negatives"]
                + row["false_positives"]
                + row["false_negatives"]
            )
            for entry in row["pii_types"]:
                bucket = type_totals.setdefault(
                    entry["pii_type"], {"tp": 0, "fn": 0, "records": 0}
                )
                bucket["tp"] += entry["true_positives"]
                bucket["fn"] += entry["false_negatives"]
                bucket["records"] += 1

    assert records == metrics.sample_count
    assert totals["true_positives"] == metrics.true_positives
    assert totals["true_negatives"] == metrics.true_negatives
    assert totals["false_positives"] == metrics.false_positives
    assert totals["false_negatives"] == metrics.false_negatives
    for pii_type, type_metrics in metrics.pii_type_metrics.items():
        bucket = type_totals[pii_type]
        assert bucket["tp"] == type_metrics.true_positives
        assert bucket["fn"] == type_metrics.false_negatives
        assert bucket["records"] == type_metrics.sample_count


def test_record_identifiers_prefer_record_id_then_user_id_then_row():
    assert record_identifiers({}, offset=3, rows=2) == ([3, 4], ["3", "4"])
    batch = {"other_fields": {"record_id": ["a", "b"], "user_id": ["x", "y"]}}
    assert record_identifiers(batch, offset=0, rows=2) == ([0, 1], ["a", "b"])
    batch = {"other_fields": {"user_id": ["x", "y"]}}
    assert record_identifiers(batch, offset=0, rows=2) == ([0, 1], ["x", "y"])


def test_per_record_rows_reject_mismatched_shapes():
    generator = torch.Generator().manual_seed(7)
    batch = _random_batch(generator, rows=3)
    with pytest.raises(ValueError):
        per_record_rows(
            route="matched",
            global_rows=[0, 1],
            record_ids=["a", "b"],
            predicted_copy=batch["predicted_copy"],
            copy_mask=batch["copy_mask"],
            edit_mask=batch["edit_mask"],
            pii_type_masks=batch["pii_type_masks"],
        )


def _write_artifacts(run_dir, *, conditioned=True, routes=("matched",)):
    generator = torch.Generator().manual_seed(11)
    writer = RecordWriter(run_dir)
    metrics_by_route = {}
    for route in routes:
        batch = _random_batch(generator, rows=6)
        replacement_correct = batch["replacement_correct"] if conditioned else None
        gate = CopyEditMetrics()
        gate.update(
            predicted_copy=batch["predicted_copy"],
            copy_mask=batch["copy_mask"],
            edit_mask=batch["edit_mask"],
            pii_type_masks=batch["pii_type_masks"],
            replacement_correct=replacement_correct,
        )
        rows = per_record_rows(
            route=route,
            global_rows=range(6),
            record_ids=[f"{route}-{index}" for index in range(6)],
            predicted_copy=batch["predicted_copy"],
            copy_mask=batch["copy_mask"],
            edit_mask=batch["edit_mask"],
            pii_type_masks=batch["pii_type_masks"],
            replacement_correct=replacement_correct,
        )
        writer.write(route, rows)
        if conditioned:
            valid = batch["copy_mask"] | batch["edit_mask"]
            correct = batch["replacement_correct"]
            metrics = ProfileConditionedMetrics(gate=gate)
            metrics.replacement_correct = int(
                correct[batch["edit_mask"]].sum().item()
            )
            metrics.replacement_count = int(batch["edit_mask"].sum().item())
            metrics.story_correct = int(correct.sum().item())
            metrics.story_token_count = int(valid.sum().item())
            metrics.story_exact_match = int(
                (correct | ~valid).all(dim=1).sum().item()
            )
            metrics_by_route[route] = metrics
        else:
            metrics_by_route[route] = gate
        writer.reconcile(route, metrics_by_route[route])
    writer.close()
    artifacts.write_manifest(
        run_dir,
        {
            "artifact_schema_version": artifacts.ARTIFACT_SCHEMA_VERSION,
            "evaluator": "profile_conditioned_regen" if conditioned else "regen_copy_edit",
            "metrics_schema_version": 4 if conditioned else 3,
            "experiment_name": "fixture",
            "architecture": "profile_conditioned_regen_qwen3",
            "base_model": "Qwen/Qwen3-0.6B",
            "checkpoint_path": "models/fixture/model.pth",
            "checkpoint_sha256": None,
            "dataset": {
                "task": "spy_legal_questions",
                "dataset_name": "mks-logic/SPY",
                "revision": "fixture",
                "sample_count": 6,
                "skipped_record_count": 0,
                "source_record_count": 6,
            },
            "same_value_targets": True,
            "evaluation": {"seed": 42, "copy_threshold": 0.5, "batch_size": 6},
            "routes": list(routes),
            "records": 6,
            "shard_count": 1,
        },
    )
    return metrics_by_route


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_compute_metrics_derives_the_report_tables(tmp_path):
    run_dir = tmp_path / "spy_legal_questions"
    metrics_by_route = _write_artifacts(run_dir)
    metrics_dir = compute_metrics(run_dir)

    gate = _read_csv(metrics_dir / "gate_summary.csv")
    assert len(gate) == 1
    row = gate[0]
    expected = metrics_by_route["matched"].gate
    assert int(row["true_positives"]) == expected.true_positives
    assert int(row["false_positives"]) == expected.false_positives
    assert float(row["tpr"]) == pytest.approx(expected.tpr)
    assert float(row["tnr"]) == pytest.approx(expected.tnr)
    # Precision is derived here; the frozen JSON never carried it.
    assert float(row["precision"]) == pytest.approx(
        expected.true_positives
        / (expected.true_positives + expected.false_positives)
    )

    types = _read_csv(metrics_dir / "pii_type_recall.csv")
    assert {entry["pii_type"] for entry in types} == {"EMAIL", "NAME"}
    for entry in types:
        reference = expected.pii_type_metrics[entry["pii_type"]]
        assert int(entry["true_positives"]) == reference.true_positives
        assert float(entry["tpr"]) == pytest.approx(reference.tpr)
        # Recall-only by construction: ordinary tokens carry no PII type.
        assert "false_positives" not in entry
        assert "tnr" not in entry

    replacement = _read_csv(metrics_dir / "replacement.csv")[0]
    conditioned = metrics_by_route["matched"]
    assert int(replacement["replacement_correct"]) == conditioned.replacement_correct
    attempted = int(replacement["replacement_correct_on_predicted_edit"])
    copied = int(replacement["replacement_correct_on_predicted_copy"])
    assert attempted + copied == conditioned.replacement_correct
    assert float(replacement["attempted_replacement_accuracy"]) == pytest.approx(
        attempted / expected.true_positives
    )

    per_record = _read_csv(metrics_dir / "per_record.csv")
    assert len(per_record) == 6
    assert [entry["record_id"] for entry in per_record] == [
        f"matched-{index}" for index in range(6)
    ]

    checks = _read_csv(metrics_dir / "checks.csv")
    by_name = {entry["check"]: entry for entry in checks}
    assert by_name["counters_sum_to_valid_tokens"]["passed"] == "True"
    assert by_name["records_match_manifest"]["passed"] == "True"
    # Types may overlap, so the check is >=, not ==.
    assert by_name["type_edit_tokens_versus_gate_edit_tokens"]["passed"] == "True"

    assert (run_dir / "REPORT_INSTRUCTIONS.md").is_file()
    manifest = artifacts.read_manifest(run_dir)
    assert manifest["metrics"]["routes"] == ["matched"]
    assert manifest["metrics"]["checks_passed"] is True


def test_compute_metrics_writes_the_route_delta_for_a_control_run(tmp_path):
    run_dir = tmp_path / "controlled"
    _write_artifacts(run_dir, routes=("matched", "shuffled"))
    metrics_dir = compute_metrics(run_dir)
    gate = _read_csv(metrics_dir / "gate_summary.csv")
    assert [entry["route"] for entry in gate] == ["matched", "shuffled"]
    deltas = {entry["metric"]: entry for entry in _read_csv(metrics_dir / "route_delta.csv")}
    assert "tpr" in deltas
    assert float(deltas["tpr"]["delta"]) == pytest.approx(
        float(deltas["tpr"]["matched"]) - float(deltas["tpr"]["shuffled"])
    )


def test_gate_only_run_omits_the_replacement_table(tmp_path):
    run_dir = tmp_path / "gate_only"
    _write_artifacts(run_dir, conditioned=False)
    metrics_dir = compute_metrics(run_dir)
    assert not (metrics_dir / "replacement.csv").exists()
    types = _read_csv(metrics_dir / "pii_type_recall.csv")
    # Undefined, written as an empty cell, not as zero.
    assert all(entry["replacement_accuracy"] == "" for entry in types)


def test_writer_discards_the_shard_when_totals_disagree(tmp_path):
    run_dir = tmp_path / "mismatch"
    writer = RecordWriter(run_dir)
    writer.write(
        "matched",
        [
            {
                "global_row": 0,
                "record_id": "a",
                "route": "matched",
                "valid_tokens": 4,
                "true_positives": 1,
                "true_negatives": 2,
                "false_positives": 0,
                "false_negatives": 1,
                "replacement_correct": None,
                "replacement_correct_on_predicted_edit": None,
                "story_correct": None,
                "story_exact_match": None,
                "pii_types": [],
            }
        ],
    )
    disagreeing = CopyEditMetrics(true_positives=99, sample_count=1)
    with pytest.raises(RuntimeError, match="disagree"):
        writer.reconcile("matched", disagreeing)
    writer.discard()
    assert not artifacts.has_records(run_dir)


def test_read_manifest_rejects_a_foreign_schema_version(tmp_path):
    artifacts.write_manifest(tmp_path, {"artifact_schema_version": 999})
    with pytest.raises(ValueError, match="artifact schema version"):
        artifacts.read_manifest(tmp_path)


def test_artifact_run_directory_matches_the_metrics_json_run_name():
    from src.edit_regen.evaluation.regen import _output_path

    run_dir = artifacts.artifact_run_directory(
        "evaluation_outputs/artifacts",
        "experiment",
        "models/some_run/model.pth",
        "spy_legal_questions",
    )
    json_path = _output_path(
        "evaluation_outputs",
        "experiment",
        "models/some_run/model.pth",
        "spy_legal_questions",
        profile_conditioned=True,
    )
    assert run_dir.parts[-2:] == ("some_run", "spy_legal_questions")
    assert json_path.parent.name == "some_run"


def test_report_bundle_rolls_up_several_tasks(tmp_path):
    from src.edit_regen.evaluation.regen.report import build_report_bundle

    root = tmp_path / "artifacts"
    for task in ("spy_legal_questions", "spy_medical_consultations"):
        run_dir = root / "fixture_run" / task
        _write_artifacts(run_dir)
        compute_metrics(run_dir)
    bundles = build_report_bundle(root)
    assert len(bundles) == 1
    summary = _read_csv(bundles[0] / "dataset_summary.csv")
    assert [entry["task"] for entry in summary] == [
        "spy_legal_questions",
        "spy_medical_consultations",
    ]
    assert all(entry["same_value_targets"] == "True" for entry in summary)
    provenance = _read_csv(bundles[0] / "provenance.csv")
    assert all(entry["dataset_name"] == "mks-logic/SPY" for entry in provenance)
    bundle_manifest = json.loads(
        (bundles[0] / "manifest.json").read_text(encoding="utf-8")
    )
    assert bundle_manifest["tasks"] == [
        "spy_legal_questions",
        "spy_medical_consultations",
    ]


def test_report_bundle_refuses_to_mix_checkpoints(tmp_path):
    from src.edit_regen.evaluation.regen.report import build_report_bundle

    root = tmp_path / "artifacts"
    for task in ("a", "b"):
        run_dir = root / "fixture_run" / task
        _write_artifacts(run_dir)
        compute_metrics(run_dir)
    manifest = artifacts.read_manifest(root / "fixture_run" / "b")
    manifest["checkpoint_sha256"] = "deadbeef"
    artifacts.write_manifest(root / "fixture_run" / "b", manifest)
    with pytest.raises(ValueError, match="disagree"):
        build_report_bundle(root)
