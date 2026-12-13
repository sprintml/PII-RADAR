"""How much of a scrubber's cost is the engine: the same system timed on `transformers` and on vLLM.

Three protocols measure it, and they are not interchangeable:

* FULL -- both engines ran all 172,034 documents of the seven external benchmarks. Only OpenPipe and Privasis
  Cleaner 0.6B have this, because a full transformers pass of a 0.6B rewriter is ~200 GPU-h.
* MATCHED -- both engines ran ONE byte-identical 924-document sample (`time_cost_engine_matched.sbatch`). This
  scales to the models FULL cannot reach; the two systems with both protocols say how far it drifts.
* SAMPLED -- the older, larger transformers-only sample (`time_cost_anonymizer_transformers.sbatch`), kept as a
  second independent draw for the Anonymizer 0.6B.

Every rate here is MIX-MATCHED: each benchmark's own rate weighted by that benchmark's FULL document count. On a
complete run that equals pooling raw seconds over raw documents; on a sample it is the only honest corpus rate,
because the samples are deliberately not proportional (nemotron carries 58 % of the documents but the long-record
benchmarks cost 20x more per document).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from .pooling import (
    BENCHMARK_INPUT,
    BENCHMARKS,
    CPU_DEVICE,
    FULL_PROTOCOLS,
    MASKER_TRACK,
    MATCHED,
    REWRITER_TRACK,
    SAMPLE_PROTOCOLS,
    SAMPLED,
    TRANSFORMERS,
    VLLM,
    Row,
    collapse,
    measure_input,
    mix_matched_seconds_per_document,
    pool_by_benchmark,
)

# The comparison's three protocols, widest population first. `FULL` is a family (a tag's own runs, or a
# re-timing that supersedes them); the other two are single trees.
FULL: Final = "full"
PROTOCOL_FAMILIES: Mapping[str, frozenset[str]] = {
    FULL: FULL_PROTOCOLS,
    MATCHED: frozenset({MATCHED}),
    SAMPLED: frozenset({SAMPLED}),
}

# Every system with a transformers measurement, plus the vLLM-only ones, ours last. Presidio has no model to serve.
# The systems with no generation loop keep a row: they show that the engine gap is a property of autoregressive
# rewriting, not of scrubbing, and simply have no vLLM column.
ROWS: tuple[Row, ...] = (
    Row("piiranha", "Piiranha", MASKER_TRACK),
    Row("privacy_filter", "OPF", MASKER_TRACK),
    Row("pplx", "Perplexity PII Masking", MASKER_TRACK),
    Row("scrubadub", "Scrubadub", MASKER_TRACK, CPU_DEVICE),
    Row("openpipe", "OpenPipe (masks)", MASKER_TRACK),
    Row("anonymizer_0_6b", "Anonymizer 0.6B", REWRITER_TRACK),
    Row("anonymizer_1_7b", "Anonymizer 1.7B", REWRITER_TRACK),
    Row("anonymizer_4b", "Anonymizer 4B", REWRITER_TRACK),
    Row("privasis_cleaner", "Privasis Cleaner 0.6B (remove)", REWRITER_TRACK),
    Row("privasis_cleaner_replace", "Privasis Cleaner 0.6B", REWRITER_TRACK),
    Row("privasis_cleaner_4b_replace", "Privasis Cleaner 4B", REWRITER_TRACK),
    Row("openpipe_radar", "OpenPipe", REWRITER_TRACK, shares_timing_with="openpipe"),
    Row("radar_lora_2x", "PII-RADAR", REWRITER_TRACK),
)


@dataclass(frozen=True)
class Rate:
    """One `(system, engine, protocol)` measurement, as a corpus rate."""

    seconds_per_document: float
    documents: int
    benchmarks: int
    protocol: str
    max_concurrency: int
    borrowed_from: str = ""

    @property
    def sampled(self) -> bool:
        """Whether this rate comes from a slice of each benchmark rather than all of it."""
        return self.protocol in SAMPLE_PROTOCOLS

    @property
    def gpu_hours_per_million(self) -> float:
        return self.seconds_per_document * 1e6 / 3600.0


def corpus_documents(benchmarks: Collection[str] = BENCHMARKS) -> dict[str, int]:
    """How many documents each benchmark actually holds -- the weights a mix-matched rate uses."""
    return {b: measure_input(Path(BENCHMARK_INPUT.format(benchmark=b)))[0] for b in benchmarks}


def rates_for(
    runs: Path,
    chars_by_benchmark: dict[str, float],
    documents_by_benchmark: Mapping[str, int],
    *,
    rows: Collection[Row] = ROWS,
    protocol: str = FULL,
    benchmarks: Collection[str] = BENCHMARKS,
) -> dict[tuple[str, str], Rate]:
    """Every `(tag, engine)` measured under one protocol, as a mix-matched corpus rate.

    A measurement covering fewer than all seven benchmarks is dropped rather than extrapolated: its missing
    corpora are exactly the ones a mix-matched weight cannot stand in for.
    """
    tags = {row.tag for row in rows} | {row.shares_timing_with for row in rows if row.shares_timing_with}
    by_benchmark = pool_by_benchmark(
        runs, chars_by_benchmark, tags=tags, benchmarks=benchmarks, protocols=PROTOCOL_FAMILIES[protocol]
    )
    rates: dict[tuple[str, str], Rate] = {}
    for (tag, engine), entry in collapse(by_benchmark).items():
        per_benchmark = {b: v for (t, e, b), v in by_benchmark.items() if (t, e) == (tag, engine)}
        if len(per_benchmark) < len(benchmarks):
            continue
        rates[(tag, engine)] = Rate(
            seconds_per_document=mix_matched_seconds_per_document(per_benchmark, documents_by_benchmark),
            documents=entry.documents,
            benchmarks=len(per_benchmark),
            protocol=entry.protocol,
            max_concurrency=entry.max_concurrency,
        )
    return rates


def rate_for(row: Row, engine: str, rates: Mapping[tuple[str, str], Rate]) -> Rate | None:
    """The measurement a row reports on one engine: its own, else that of the row whose generation it shares,
    marked as borrowed."""
    own = rates.get((row.tag, engine))
    if own is not None or not row.shares_timing_with:
        return own
    shared = rates.get((row.shares_timing_with, engine))
    return None if shared is None else replace(shared, borrowed_from=row.shares_timing_with)


@dataclass(frozen=True)
class Comparison:
    """One system's two engines under one protocol, and what the engine is worth."""

    row: Row
    protocol: str
    transformers: Rate | None
    vllm: Rate | None

    @property
    def speedup(self) -> float | None:
        """How many times faster vLLM is. None unless both engines were measured at all."""
        if self.transformers is None or self.vllm is None:
            return None
        return self.transformers.seconds_per_document / self.vllm.seconds_per_document

    @property
    def cross_protocol(self) -> bool:
        """Whether a sample is paired against a full pass, so the ratio is an estimate. Production and re-timed
        runs both cover the whole corpus and pair cleanly."""
        measured = {rate.sampled for rate in (self.transformers, self.vllm) if rate is not None}
        return len(measured) > 1


def compare(
    rates: Mapping[tuple[str, str], Rate],
    *,
    protocol: str,
    rows: Collection[Row] = ROWS,
    fallback: Mapping[tuple[str, str], Rate] | None = None,
) -> list[Comparison]:
    """Pair each row's two engines, keeping rows that have at least one of them.

    `fallback` fills an engine this protocol never measured from another protocol's rates -- the Anonymizers
    were sampled on transformers but run at full population on vLLM. Such a pairing is cross-protocol, and
    `Comparison.cross_protocol` flags it from the protocol each `Rate` carries.
    """
    paired = []
    for row in rows:
        engines = {name: rate_for(row, name, rates) for name in (TRANSFORMERS, VLLM)}
        # A row this protocol never touched is not in this block at all: borrowing BOTH engines would just
        # reprint the fallback's numbers under someone else's heading.
        if all(rate is None for rate in engines.values()):
            continue
        if fallback is not None:
            engines = {name: rate or rate_for(row, name, fallback) for name, rate in engines.items()}
        paired.append(Comparison(row, protocol, engines[TRANSFORMERS], engines[VLLM]))
    return paired


def drift(full: Mapping[tuple[str, str], Rate], sample: Mapping[tuple[str, str], Rate]) -> dict[tuple[str, str], float]:
    """Sampled rate / full-population rate, for every `(tag, engine)` measured both ways: the control that says
    how far a sample-only row may sit from the corpus rate it stands in for."""
    return {
        key: sample[key].seconds_per_document / full[key].seconds_per_document
        for key in sample.keys() & full.keys()
    }


def extrapolate_seconds_per_document(
    measured: Mapping[str, float],
    reference: Mapping[str, float],
    documents_by_benchmark: Mapping[str, int],
    *,
    factor_reference: Mapping[str, float] | None = None,
) -> tuple[float, float]:
    """A corpus rate for a model timed on only SOME benchmarks, and the share of cost actually measured.

    The model's slowdown against a reference that ran everywhere (the 0.6B) is taken on the benchmarks both ran,
    weighted by each one's share of a full pass's clock (not of its documents: REDACT is 8 % of the documents and
    43 % of the time), then applied to the reference's rates on the rest and mix-matched over the full document
    counts. It assumes the slowdown is a property of the model; the returned share says how far that is stretched,
    and the per-benchmark ratios should agree (the Anonymizers' do; Privasis Cleaner 4B's, 0.29x on nemotron and
    1.09x on REDACT, do not).

    `factor_reference` is the reference timed on the SAME draw as `measured`, when that differs from the
    full-sweep `reference` supplying the shape. It keeps a sampling difference between draws out of the factor:
    the 0.6B costs 21.7 s/doc on REDACT in one draw and 13.2 in another, so a factor taken across draws would
    understate the 1.7B and 4B by ~40 % on the benchmark carrying 43 % of the clock.
    """
    against = reference if factor_reference is None else factor_reference
    covered = measured.keys() & against.keys()
    if not covered:
        raise ValueError("no benchmark was measured on both this model and the reference")
    weighted = {b: rate * documents_by_benchmark[b] for b, rate in reference.items()}
    total = sum(weighted.values())
    shares = {b: w / total for b, w in weighted.items()}
    within = sum(shares[b] for b in covered)
    factor = sum(measured[b] / against[b] * shares[b] for b in covered) / within
    # With a same-draw factor every benchmark is carried from the reference shape, the covered ones included:
    # mixing a measured rate from one draw with carried rates from another would bring the draw difference back.
    if factor_reference is None:
        rates = {b: measured.get(b, reference[b] * factor) for b in reference}
    else:
        rates = {b: reference[b] * factor for b in reference}
    seconds = sum(rate * documents_by_benchmark[b] for b, rate in rates.items())
    return seconds / sum(documents_by_benchmark[b] for b in rates), within
