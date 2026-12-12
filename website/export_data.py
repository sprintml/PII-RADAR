"""Export the frames behind the paper's leakage figures to website/data/*.json (CPU only).

Run from the repo root:  PYTHONPATH=. uv run python website/export_data.py
"""
import json
from pathlib import Path

from src.edit_regen.visualization.paper import _keywords, visual_index

OUT = Path(__file__).parent / "data"
PANELS = ["informia_missed_tpr", "informia_ours_gain", "extraction_ours_gain",
          "informia_joint_random_detection_relation", "extraction_joint_gain_relation"]

index = visual_index()
for name in PANELS:
    family = index[name]
    options, _ = family.options(name)
    kinds = family.module().KINDS
    spec = kinds[options.pop("kind", "relation")]
    build = {k: v for k, v in options.items() if k in _keywords(spec.build)}
    frame = spec.build(family.data(), **build)
    (OUT / f"{name}.json").write_text(frame.to_json(orient="records", double_precision=4))
    print(f"== {name} {frame.shape}\n{frame.head(40).to_string()}\n")
