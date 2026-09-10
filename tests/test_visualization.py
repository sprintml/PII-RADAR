"""Scientific joins, denominator handling, input isolation and paper exports."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from src.edit_regen.visualization.data import (
    MEAN,
    SHUFFLED,
    TABLES,
    Bundle,
    DataError,
    collect,
    load_bundle,
    load_config,
    sha256,
    validate_bundle,
    write_json,
)
from src.edit_regen.visualization.export import Writer, tex_escape
from src.edit_regen.visualization.style import (
    COLORS,
    ONECOL,
    TWOCOL,
    figure,
    paper_style,
)
from src.edit_regen.visualization.vae import wilson


@pytest.fixture
def tiny_bundle(tmp_path):
    stages = [
        {"label": "3ep", "epoch": 3, "phase": "first", "directory": "3ep", "checkpoint_prefix": "a"},
        {"label": "5ep", "epoch": 6, "phase": "second", "directory": "5ep", "checkpoint_prefix": "b"},
    ]
    manifests = {}
    tables = {
        k: []
        for k in [
            "route_summary",
            "field_accuracy",
            "field_diversity",
            "field_format",
            "field_format_templates",
            "validity",
            "posterior_summary",
            "posterior_coordinates",
            "retrieval",
            "per_profile",
            "examples",
        ]
    }
    for stage in stages:
        for subset in ["ours", "mockaroo"]:
            base = {
                "stage": stage["label"],
                "epoch": stage["epoch"],
                "subset": subset,
                "variational": True,
            }
            manifests[(stage["label"], subset)] = {
                "profiles": 2,
                "heldout_split_rows": 10,
                "cache_manifest_sha256": subset,
                "batch_size": 2,
                "seed": 1,
                "decoder_tokenizer": {"repository": "test", "revision": "v1"},
                "latent_dim": 2,
                "latent_slots": 1,
                "latent_width": 2,
                "profile_keys": ["iban", "email"],
                "eval_tasks": [subset],
                "routes": [MEAN, SHUFFLED],
                "variational": True,
                "integrity": {"verified": True},
                "checkpoint_sha256": stage["checkpoint_prefix"] * 64,
                "metrics": {"scored_fields": ["iban", "email"]},
            }
            for route in [MEAN, SHUFFLED]:
                tables["route_summary"].append(
                    {
                        **base,
                        "route": route,
                        "profiles": 2,
                        "tokens": 6,
                        "overall_accuracy": 2 / 3,
                        "ce_per_token": 5 / 3,
                    }
                )
                for n, length, acc, ce in [(0, 2, 0.5, 1), (1, 4, 0.75, 2)]:
                    tables["per_profile"].append(
                        {
                            **base,
                            "route": route,
                            "source_index": n,
                            "source_id": str(n),
                            "length": length,
                            "overall_accuracy": acc,
                            "value_accuracy": acc,
                            "ce_per_token": ce,
                            "parse_valid": n,
                            "schema_valid": 1,
                            "complete_schema": 1,
                        }
                    )
                tables["examples"].append(
                    {
                        **base,
                        "route": route,
                        "global_row": 0,
                        "source_index": 0,
                        "target_text": "email: a&b@example.test",
                        "decoded_text": "email: a&c@example.test",
                    }
                )
                for flag, count in [
                    ("parse_valid", 1),
                    ("schema_valid", 2),
                    ("complete_schema", 2),
                ]:
                    tables["validity"].append(
                        {
                            **base,
                            "route": route,
                            "flag": flag,
                            "count": count,
                            "rate": count / 2,
                        }
                    )
                for field in ["iban", "email"]:
                    tables["field_accuracy"].append(
                        {
                            **base,
                            "route": route,
                            "field": field,
                            "value_tokens": 2,
                            "value_accuracy": 0.5,
                        }
                    )
            for route in [MEAN, SHUFFLED, "target"]:
                for field in ["iban", "email"]:
                    row = {
                        **base,
                        "route": route,
                        "field": field,
                        "source": "target" if route == "target" else "predicted",
                        "values": 2,
                    }
                    support = 2 if route == "target" else 1
                    coverage = 0 if subset == "mockaroo" and field == "email" else 0.5
                    tables["field_diversity"].append(
                        {
                            **row,
                            "effective_support": support,
                            "distinct_values": support,
                        }
                    )
                    tables["field_format"].append(
                        {
                            **row,
                            "template_match_rate": coverage,
                            "checksum_checked": 1 if field == "iban" else np.nan,
                            "checksum_valid_rate": 1 if field == "iban" else np.nan,
                        }
                    )
                    tables["field_format_templates"].append(
                        {**row, "rank": 1, "template": "A2D2", "count": 1, "share": 0.5}
                    )
            for coordinate in [0, 1]:
                tables["posterior_coordinates"].append(
                    {
                        **base,
                        "coordinate": coordinate,
                        "mu_variance": 0.1,
                        "expected_sigma_squared": 0.01,
                        "aggregate_variance": 0.11,
                    }
                )
            tables["posterior_summary"].append(
                {**base, "posterior_std_mean": 0.1, "profiles": 2}
            )
            tables["retrieval"].append(
                {**base, "retrieval_accuracy": 1, "cohort_size": 2}
            )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("version: 1\n")
    config = {
        "vae": {"stages": stages},
        "subsets": ["ours", "mockaroo"],
        "data_root": tmp_path / "plot_data",
        "output_root": tmp_path / "plots_out",
        "config_path": config_path,
        "formats": ["png", "pdf", "svg"],
        "dpi": 120,
        "dm": {"file": "dm/result.json"},
        "regen": {"file": "regen/result.json"},
    }
    return Bundle(
        config,
        {k: pd.DataFrame(rows) for k, rows in tables.items()},
        manifests,
        {"files": [], "derived_files": []},
        {},
        {},
    )


def test_epoch_mapping_and_paths_do_not_depend_on_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert [s["epoch"] for s in config["vae"]["stages"]] == [3, 4, 14, 24, 27, 37, 38]
    assert [s["phase"] for s in config["vae"]["stages"]][:2] == ["AE · 10M pool", "AE · 10M pool"]
    assert config["data_root"].name == "plot_data"
    assert config["data_root"].parent != tmp_path


def test_compatible_cohorts_and_token_weighting(tiny_bundle):
    result = validate_bundle(tiny_bundle)
    assert result["evaluations"] == 4
    # The macro average .625 is deliberately different from token-weighted 2/3.
    assert result["per_profile_rows"] == 16


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("cohort", "Cohort changed"),
        ("duplicate", "Duplicate"),
        ("token_weighting", "aggregate disagrees"),
        ("denominator", "denominator"),
        ("posterior", "geometry"),
        ("target", "Target cohort"),
        ("missing_field", "Missing identifier"),
        ("protocol", "Incompatible"),
    ],
)
def test_corrupt_scientific_inputs_fail(tiny_bundle, mutation, match):
    b = tiny_bundle
    if mutation == "cohort":
        b.tables["per_profile"].loc[0, "source_id"] = "different"
    elif mutation == "duplicate":
        b.tables["field_accuracy"] = pd.concat(
            [b.tables["field_accuracy"], b.tables["field_accuracy"].iloc[[0]]]
        )
    elif mutation == "token_weighting":
        b.tables["route_summary"].loc[0, "overall_accuracy"] = 0.625
    elif mutation == "denominator":
        b.tables["field_format"].loc[0, "checksum_checked"] = 3
    elif mutation == "posterior":
        b.tables["posterior_coordinates"].loc[0, "aggregate_variance"] = 0.1
    elif mutation == "target":
        ix = b.tables["field_diversity"].index[
            b.tables["field_diversity"].route.eq("target")
        ][0]
        b.tables["field_diversity"].loc[ix, "effective_support"] = 1
    elif mutation == "missing_field":
        b.tables["field_format"] = b.tables["field_format"].iloc[1:]
    elif mutation == "protocol":
        b.manifests[("5ep", "ours")]["seed"] = 4
    with pytest.raises(DataError, match=match):
        validate_bundle(b)


def test_zero_coverage_is_missing_and_ratio_is_target_normalized(tiny_bundle):
    assert np.isnan(
        tiny_bundle.field_matrix(
            "field_format",
            "template_match_rate",
            "mockaroo",
            fields=["email"],
            coverage=True,
        )
    ).all()
    np.testing.assert_array_equal(
        tiny_bundle.field_matrix(
            "field_diversity", "effective_support", "ours", relative=True
        ),
        [[0.5, 0.5], [0.5, 0.5]],
    )


def test_checksum_interval_uses_checked_values():
    small = wilson(0.01, 100)
    large = wilson(0.01, 10000)
    assert small[1] - small[0] > large[1] - large[0]
    assert np.isnan(wilson(0.01, 0)).all()
    assert wilson(0, 100)[0] == 0
    assert wilson(1, 100)[1] == 1


def test_snapshot_renders_without_original_paths_and_detects_tampering(tiny_bundle):
    b = tiny_bundle
    root = b.config["data_root"]
    index = {"files": [], "derived_files": []}
    # The first stage is written as an autoencoder evaluation: deterministic route
    # names, no posterior tables, zero latent geometry.
    aliases = {MEAN: "deterministic", SHUFFLED: "shuffled_deterministic"}
    for (label, subset), manifest in b.manifests.items():
        directory = root / "vae" / label / subset
        autoencoder = label == "3ep"
        if autoencoder:
            manifest = {
                **manifest,
                "variational": False,
                "latent_dim": 0,
                "latent_slots": 0,
                "latent_width": 0,
                "routes": [aliases[r] for r in manifest["routes"]],
            }
        write_json(directory / "manifest.json", manifest)
        for name, frame in b.tables.items():
            if autoencoder and name.startswith("posterior"):
                continue
            target = directory / "metrics" / f"{name}.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            frame = frame.loc[frame.stage.eq(label) & frame.subset.eq(subset)].drop(
                columns=["stage", "subset", "epoch", "variational"]
            )
            if autoencoder and "route" in frame:
                frame = frame.assign(route=frame.route.replace(aliases))
            frame.to_csv(target, index=False)
    for component in ["dm", "regen"]:
        write_json(root / b.config[component]["file"], {})
    for path in root.rglob("*"):
        if path.is_file():
            index["files"].append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256(path),
                    "source": "/original/machine/not/mounted",
                }
            )
    write_json(root / "bundle.json", index)
    restored = load_bundle(b.config)
    assert restored.validation["evaluations"] == 4
    assert restored.validation["variational_stages"] == 1
    assert restored.variational_epochs == [6]
    assert set(restored.tables["route_summary"].route) == {MEAN, SHUFFLED}
    assert restored.manifests[("3ep", "ours")]["routes"] == [MEAN, SHUFFLED]
    assert restored.phases == [("first", [3]), ("second", [6])]
    assert list(restored.x) == [0, 1]
    changed = root / "vae/3ep/ours/metrics/route_summary.csv"
    changed.write_text(changed.read_text().replace("0.6666666666666666", "0.5"))
    with pytest.raises(DataError, match="integrity check failed"):
        load_bundle(b.config)


@pytest.mark.parametrize(
    "mutation", ["metric", "retrieval_source", "retrieval_snapshot"]
)
def test_collection_preflights_copied_and_derived_inputs(tmp_path, mutation):
    pa = pytest.importorskip("pyarrow")
    source = tmp_path / "evaluation"
    metric_dir = source / "metrics"
    metric_dir.mkdir(parents=True)
    for name in TABLES:
        (metric_dir / f"{name}.csv").write_text("value\n1\n")
    write_json(
        source / "manifest.json",
        {"checkpoint_sha256": "abc", "decode_spec_id": "probe123"},
    )
    arrow = source / "decode/probe123/retrieval-shard-0.arrow"
    arrow.parent.mkdir(parents=True)

    def write_probe(value):
        table = pa.table(
            {
                "row": [0, 1],
                "source_index": [10, 20],
                "value_cross_entropy": [[value, 2.0], [3.0, 1.0]],
            }
        )
        with (
            pa.OSFile(str(arrow), "wb") as stream,
            pa.ipc.new_file(stream, table.schema) as writer,
        ):
            writer.write_table(table)

    write_probe(1.0)
    config = {
        "repository_root": tmp_path,
        "data_root": tmp_path / "snapshot",
        "vae": {
            "stages": [
                {
                    "source": "evaluation",
                    "directory": "final",
                    "checkpoint_prefix": "abc",
                }
            ]
        },
        "subsets": ["ours"],
        "dm": {"source": "dm.json", "file": "dm/result.json"},
        "regen": {"source": "regen.json", "file": "regen/result.json"},
    }
    for name in ("dm", "regen"):
        write_json(tmp_path / f"{name}.json", {})
    original = collect(config)
    assert collect(config) == original
    index_path = config["data_root"] / "bundle.json"
    original_index_hash = sha256(index_path)
    derived = config["data_root"] / original["derived_files"][0]["path"]
    if mutation == "metric":
        (metric_dir / "route_summary.csv").write_text("value\n2\n")
    elif mutation == "retrieval_source":
        write_probe(4.0)
    else:
        derived.write_text("manually changed snapshot\n")
    snapshot_hashes = {
        path: sha256(path) for path in config["data_root"].rglob("*") if path.is_file()
    }
    with pytest.raises(DataError, match="collect --refresh"):
        collect(config)
    assert sha256(index_path) == original_index_hash
    assert all(sha256(path) == digest for path, digest in snapshot_hashes.items())
    refreshed = collect(config, refresh=True)
    assert all(
        sha256(config["data_root"] / item["path"]) == item["sha256"]
        for item in refreshed["files"] + refreshed["derived_files"]
    )
    assert collect(config) == refreshed


def test_paper_style_and_exports(tiny_bundle):
    assert COLORS[:4] == ("#139FCD", "#FFD166", "#CE123E", "#052B38")
    assert ONECOL * 72.27 == pytest.approx(230)
    assert TWOCOL * 72.27 == pytest.approx(480)
    write_json(tiny_bundle.config["data_root"] / "bundle.json", {})
    writer = Writer(tiny_bundle, "vae")
    with paper_style(120):
        fig, ax = figure(height=2, title="Export verification")
        ax[0, 0].plot([0, 1], [0, 1])
        writer.figure(
            "main", "test", fig, "A test caption.", data=pd.DataFrame({"x": [0, 1]})
        )
    writer.table(
        "appendix",
        "escape",
        ["Field", "Value"],
        [["a_b", "x&y%#\\{}"]],
        "Caption with 20% & symbols.",
    )
    manifest = writer.finish(introduction="Test", checks={})
    assert "vae.py" in manifest["code_sha256"]
    assert not any(name.startswith("paper") for name in manifest["code_sha256"])
    assert set(manifest["artifacts"][0]["formats"]) == {"png", "pdf", "svg"}
    svg = (writer.root / "main/test.svg").read_text()
    assert "<text" in svg
    tex = (writer.root / "tables/appendix/escape.tex").read_text()
    assert r"a\_b" in tex and r"x\&y\%\#\textbackslash{}\{\}" in tex
    assert tex_escape("a_b & c") == r"a\_b \& c"


def test_duplicate_metric_query_is_never_silently_averaged(tiny_bundle):
    with pytest.raises(DataError, match="Expected one"):
        tiny_bundle.row("field_accuracy", field="email")
