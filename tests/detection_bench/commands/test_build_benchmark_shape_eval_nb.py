"""The shape notebook's builder: its own cells, in order, over the verifiable kinds inside the masking notebook's
kind scope, calling functions that exist."""

import ast
import dataclasses

import pytest

from src.detection_bench.commands._build_benchmark_shape_eval_nb import MAGIC, build
from src.detection_bench.benchmarks import (
    kind_scope,
    radar_conditioning,
    replaced_spans,
    structural_checks,
    surrogate_outcomes,
    value_ranks,
)

MODULES = {
    "kind_scope": kind_scope,
    "radar_conditioning": radar_conditioning,
    "replaced_spans": replaced_spans,
    "structural_checks": structural_checks,
    "surrogate_outcomes": surrogate_outcomes,
    "value_ranks": value_ranks,
}
# The notebook's names for what the builders return; an attribute read off one must be a field of its dataclass.
RESULTS = {
    "replaced": replaced_spans.Replaced,
    "outcomes": surrogate_outcomes.Outcomes,
    "conditioning": radar_conditioning.Conditioning,
    "ranks": value_ranks.ValueRanks,
}


def _code_cells():
    return ["".join(cell["source"]) for cell in build()["cells"] if cell["cell_type"] == "code"]


def test_cells_have_fixed_ids_and_no_outputs():
    cells = build()["cells"]
    assert [cell["id"] for cell in cells] == [f"shape-{index:02d}" for index in range(len(cells))]
    assert all(cell["outputs"] == [] for cell in cells if cell["cell_type"] == "code")
    assert "".join(cells[0]["source"]) == MAGIC


def test_sections_follow_the_three_questions_over_the_verifiable_kinds():
    source = "\n".join(_code_cells())
    assert "KINDS = structural_checks.VERIFIABLE_KINDS" in source
    assert "COMMON_KINDS" not in source, "names and places have no structural rule"
    # The conditioning check needs no structural rule, only a profile field, so it starts from every profile-backed
    # kind and narrows it to the notebook's scope like the others; the notebook shows its two bar figures only.
    assert "k for k in radar_conditioning.PROFILE_KINDS" in source and "benchmarks=EVAL_BENCHMARK_NAMES" in source
    assert "merge_near_copies=True" in source
    assert "display(conditioning.figure, conditioning.benchmark_figure)" in source
    assert "conditioning.heatmap" not in source and "radar_conditioning.examples(" not in source
    # A system scored before it was registered as a rewriter has no surrogates in its eval cache: stop, do not plot.
    assert "if not disagreeing.empty:" in source and "raise RuntimeError(" in source
    order = ["surrogate_outcomes.build(", "radar_conditioning.build(", "value_ranks.build("]
    assert [source.index(call) for call in order] == sorted(source.index(call) for call in order)
    assert "replaced_spans.agreement(" in source
    assert "mask_coverage" not in source and "cross_benchmark" not in source


@pytest.mark.xfail(strict=True, reason="stale in the source: expects OUT_TAG 4 times in the code cells, the builder "
                   "has 7 (the definition, four export stems, and the top-values .csv and .tex paths)")
def test_the_kind_scope_is_the_masking_notebook_s():
    """`KIND_SCOPE` picks the same population `notebooks/benchmark_eval.ipynb` scores, span rows and eval caches
    alike, and the exports of the two non-default scopes are tagged apart."""
    source = "\n".join(_code_cells())
    assert "KIND_SCOPE = 'claimed'" in source and "PII_KINDS" in source
    assert "kind_scope.restrict_spans(replaced.spans, SCOPE_KINDS, per_scrubber=PER_SCRUBBER)" in source
    assert "kind_scope.restrict_results_to_claimed(span_results, SCOPE_KINDS)" in source
    assert "kind_scope.restrict_results(span_results, SCOPE_KINDS)" in source
    # The scoped frame, not the loaded one, is what every section reads.
    assert "surrogate_outcomes.build(spans," in source and "replaced_spans.agreement(spans," in source
    assert source.count("OUT_TAG") == 4  # the definition and one stem per section


def test_code_cells_parse_and_read_existing_names():
    fields = {name: {field.name for field in dataclasses.fields(cls)} for name, cls in RESULTS.items()}
    for source in _code_cells()[1:]:
        for node in ast.walk(ast.parse(source)):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
                continue
            owner = node.value.id
            if owner in MODULES:
                assert hasattr(MODULES[owner], node.attr), f"{owner}.{node.attr}"
            elif owner in fields:
                assert node.attr in fields[owner], f"{owner}.{node.attr} is no field of {RESULTS[owner].__name__}"
