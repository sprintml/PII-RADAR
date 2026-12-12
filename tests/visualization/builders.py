"""Synthetic inputs for the figure tests: MIA and extraction dumps, detection rates and panel recipes.

Importing this module skips the importing test module when the optional plotting stack is missing.
"""

import pytest
import yaml

pd = pytest.importorskip("pandas")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("pyarrow")

from src.edit_regen.visualization import paper  # noqa: E402

PII = ["email", "phone_number"]
RATES = {
    "long_stories": {pii: {"scenario0": 0.0, "openpipe": rate, "privasis": 0.95, "anonymizer_4b": 1.0, "presidio": 0.5}
                     for pii, rate in zip(PII, (0.96, 0.69))},
}  # fmt: skip

# Extraction dumps: ten targets per PII type, the same values in every run.
VALUES = {pii: [f"{pii}-{index}" for index in range(10)] for pii in (*PII, "name")}
BASELINE_HITS = {"email": 2, "phone_number": 4}
# (survivors, hits) per PII type; openpipe's phones survive past the values the
# unscrubbed run hands back, so that cell has no denominator at all.
RUNS = {
    "scenario0": {"email": (10, 2), "phone_number": (10, 4)},
    "openpipe": {"email": (5, 3), "phone_number": (5, 1)},
    "presidio": {"email": (4, 1), "phone_number": (8, 4)},
    "privasis_cleaner": {"email": (6, 3), "phone_number": (6, 3)},
    "anonymizer_4b_masked": {"email": (6, 1), "phone_number": (6, 2)},
}


def mia_rows(models, base=10):
    """Four references and three draws per model and PII type; score = base + 2 * ref + draw."""
    return pd.DataFrame(
        [
            dict(
                model=model,
                dataset=model,
                pii_type=pii,
                ref_idx=ref,
                bootstrap_idx=draw,
                score=base + 2 * ref + draw,
            )
            for model in models
            for pii in PII
            for ref in range(4)
            for draw in range(3)
        ]
    )


def write_mia_run(directory, name, frame, *, baseline, spelling):
    """A comparison CSV and its transfer sibling, whose scores vary with draw and reference alike."""
    transfer = frame[frame.dataset != baseline].assign(model=baseline)
    transfer["score"] = 5 + transfer.ref_idx + transfer.bootstrap_idx
    for part, rows in (("", frame), (f"_{spelling}_fn", transfer)):
        wide = rows.assign(
            **{
                "AUC": rows.score + 1,
                "TPR@1%FPR": rows.score / 2,
                "TPR@5%FPR": rows.score,
            }
        )
        wide.drop(columns="score").to_csv(directory / f"{name}{part}_raw.csv", index=False)


def extraction_rows(scrubber, plan, *, epoch, dataset="long_stories"):
    """One row per target value of every PII type in `plan` (type -> (survivors, hits))."""
    rows = []
    for pii, (survivors, hits) in plan.items():
        values = VALUES[pii][-survivors:] if (scrubber, pii) == ("openpipe", "phone_number") else VALUES[pii]
        for index, value in enumerate(values[:10]):
            survived = value in values[:survivors]
            rows.append(dict(scrubber=scrubber, dataset=dataset, pii_type=pii, pii=value, epoch=epoch,
                             pii_in_training=survived, normalized_extraction=survived and index < hits))  # fmt: skip
    return pd.DataFrame(rows)


def write_figures(directory, figures):
    """A figures recipe of `figures` (combined reader, 72 dpi) in `directory`."""
    path = directory / paper.FIGURES
    path.write_text(yaml.safe_dump({"version": 1, "reader": "combined", "shared": {"style": {"dpi": 72}},
                                    "visuals": figures}, sort_keys=False))  # fmt: skip
    return path


def make_recipe(tmp_path, source, name, reader, recipe):
    """A panel family ``name`` read by ``reader`` from ``source``, linked as ``live``, in the test's recipe directory,
    beside a figures recipe of no figures."""
    root = tmp_path / f"{name}_data"
    root.mkdir()
    (root / "live").symlink_to(source, target_is_directory=True)
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({"version": 1, "rates": RATES}))
    path = tmp_path / "recipes" / "panels" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = dict(version=1, reader=reader, data_root=str(root), detection_rates=str(detection))
    path.write_text(yaml.safe_dump({**header, **recipe}))
    if not (tmp_path / "recipes" / paper.FIGURES).exists():
        write_figures(tmp_path / "recipes", {})
    return dict(root=root, detection=detection, recipe=path, config=tmp_path / "recipes")


def reader_for(module, inputs):
    """The `module`'s Reader over a family's data root and detection rates."""
    return module.Reader(inputs["root"], detection_rates=inputs["detection"])


def use_recipes(inputs, monkeypatch, visuals=None):
    """Point the combined reader at the family's recipe directory, first adding `visuals` to the family."""
    if visuals:
        recipe = yaml.safe_load(inputs["recipe"].read_text())
        recipe["visuals"].update(visuals)
        inputs["recipe"].write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(paper, "CONFIG_DIR", inputs["config"])
