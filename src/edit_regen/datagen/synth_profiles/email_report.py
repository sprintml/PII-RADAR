"""Scoring rewritten e-mail addresses against the measured real-world shape distribution.

Both paths of the contention pass end here: the report-only run scores the addresses it would write,
the writing run scores what it wrote, and the manifest records the latter.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence

import pyarrow.dataset as ds

from ..pii_quality import email_patterns as patterns

Echo = Callable[[str], None]


def classify_pairs(pairs: Sequence[tuple[str, str]]) -> dict[str, object]:
    """Classify `(name, address)` pairs, the measurement both report paths end in.

    Corroboration is counted the way `coherence` counts it, on a three-character floor, because a
    shape that carries no full name token is exactly what stops the address from vouching for the name.
    """
    shapes: collections.Counter = collections.Counter()
    decorations: collections.Counter = collections.Counter()
    corroborating = 0
    for name, address in pairs:
        pattern = patterns.classify(name, address)
        shapes[pattern.shape] += 1
        decorations[pattern.decoration.key()] += 1
        folded_local = patterns.fold(address.rpartition("@")[0])
        if any(len(token) >= 3 and token in folded_local for token in patterns.name_tokens(name)):
            corroborating += 1
    return {"n": sum(shapes.values()), "shapes": shapes, "decorations": decorations, "corroborating": corroborating}


def report_on(paths: Sequence[str], limit: int) -> dict[str, object]:
    """Classify addresses already written to disk."""
    columns = ["name_canonical", "email_canonical"]
    table = ds.dataset(list(paths), format="parquet").to_table(columns=columns)
    rows = list(zip(*(table.column(name).to_pylist() for name in columns), strict=True))
    return classify_pairs([(name, address) for name, address in rows if address][:limit])


def reference_shapes(domain_class: str) -> dict[str, float]:
    reference = patterns.load_reference()
    return patterns.slice_shapes(reference["shape"], None, domain_class)  # type: ignore[index]


def print_report(measured: dict[str, object], echo: Echo) -> None:
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    n = int(measured["n"])  # type: ignore[arg-type]
    reference = reference_shapes(patterns.FREEMAIL)
    reference_total = sum(reference.values())

    echo(f"\nclassified {n:,} rewritten addresses")
    echo(f"{'shape':18} {'ours':>8} {'real freemail':>14}")
    for shape in patterns.SHAPES:
        echo(f"  {shape:16} {shapes.get(shape, 0) / n:8.2%} {reference.get(shape, 0) / reference_total:14.2%}")
    echo(f"\njensen-shannon vs real freemail: {patterns.jensen_shannon(shapes, reference):.4f}")
    echo(f"support coverage:                {patterns.support_coverage(shapes, reference):.2%}")

    decorations: collections.Counter = measured["decorations"]  # type: ignore[assignment]
    echo("\ndecorations")
    for key, count in decorations.most_common(10):
        echo(f"  {key:42} {count / n:7.2%}")
    echo(f"\nname token inside the local part: {int(measured['corroborating']) / n:.2%}")  # type: ignore[arg-type]


def rewrite_summary(measured: dict[str, object], *, escalated: int, n_present: int) -> dict[str, object]:
    """The manifest's `email_rewrite` section for a pass that settled `n_present` addresses."""
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    reference = reference_shapes(patterns.FREEMAIL)
    return {
        "addresses": n_present,
        "escalated_for_contention": escalated,
        "shape_share": {shape: count / int(measured["n"]) for shape, count in shapes.most_common()},  # type: ignore[arg-type]
        "jensen_shannon_vs_real_freemail": patterns.jensen_shannon(shapes, reference),
        "support_coverage": patterns.support_coverage(shapes, reference),
        "note": "status_counts predate this pass and are stale for EMAIL spans",
    }
