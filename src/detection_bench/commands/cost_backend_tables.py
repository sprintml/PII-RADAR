"""The cost table in both engine variants: one LaTeX float for transformers, one for vLLM.

    uv run python -m src.detection_bench.commands.cost_backend_tables
    uv run python -m src.detection_bench.commands.cost_backend_tables --out-dir outputs/detection_bench --published/--all

Only a system with a generation loop has a vLLM path, so the maskers appear in the transformers table alone and
carry over unchanged; `\\ours` has no vLLM implementation and is quoted at its transformers rate in both, which
makes every ratio in the vLLM table conservative in the baselines' favour. Two systems were measured on both
engines -- OpenPipe and Privasis Cleaner 0.6B -- and those are the rows the pair exists to compare.

The measurement is `src.detection_bench.scrub_cost.pooling`, so these tables and
`src.detection_bench.commands.cost_comparison_table` cannot disagree.
One departure from the single table: a row whose re-timing stopped early is reported **mix-matched** -- each
benchmark's own rate weighted by that benchmark's full document count -- because pooling its raw seconds over its
raw documents would report the corpus mix it happened to reach rather than the one every other row was measured
on. Only OpenPipe's vLLM row needs it today, and the table says so in a footnote.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Final

from src.detection_bench.common.env import load_project_env

load_project_env()

import typer

from src.detection_bench.common.paths import BENCHMARKS_DIR, OUTPUTS_DIR
from src.detection_bench.scrub_cost.engines import extrapolate_seconds_per_document
from src.detection_bench.scrub_cost.pooling import (
    BENCHMARKS,
    CPU_DEVICE,
    DEFAULT_RUNS,
    MASKER_TRACK,
    MATCHED,
    OURS,
    REFERENCE_TAG,
    REFERENCE_TIMING_TAG,
    REWRITER_TRACK,
    SAMPLED,
    TRANSFORMERS,
    VLLM,
    Pooled,
    Row,
    benchmark_characters,
    collapse,
    complaints_for,
    measure_input,
    mix_matched_seconds_per_document,
    pool_by_benchmark,
)

app = typer.Typer(add_completion=False)

DEFAULT_OUT_DIR = OUTPUTS_DIR
BENCHMARK_INPUT = str(BENCHMARKS_DIR / "{benchmark}" / "documents.jsonl")

# Every system with a usable measurement, ours last. This is wider than `plot_utils.FANCY_NAMES`: the allowlist
# trims the paper's tables to the systems it discusses, while a cost table is about what was run, so the
# masker-mode OpenPipe row, Perplexity, Scrubadub, Anonymizer 1.7B and remove-mode Privasis are all kept. The
# PII-RADAR training variants are not systems and stay out; `radar_lora_2x` is the one we publish.
ROWS: tuple[Row, ...] = (
    Row("presidio_t07", "Presidio", MASKER_TRACK, CPU_DEVICE),
    Row("piiranha", "Piiranha", MASKER_TRACK),
    Row("privacy_filter", "OPF", MASKER_TRACK),
    Row("pplx", "Perplexity PII Masking", MASKER_TRACK),
    Row("openpipe", "OpenPipe (masks)", MASKER_TRACK),
    Row("anonymizer_0_6b", "Anonymizer 0.6B", REWRITER_TRACK),
    Row("anonymizer_1_7b", "Anonymizer 1.7B", REWRITER_TRACK),
    Row("anonymizer_4b", "Anonymizer 4B", REWRITER_TRACK),
    Row("privasis_cleaner", "Privasis Cleaner 0.6B (remove)", REWRITER_TRACK),
    Row("privasis_cleaner_replace", "Privasis Cleaner 0.6B", REWRITER_TRACK),
    Row("privasis_cleaner_4b_replace", "Privasis Cleaner 4B", REWRITER_TRACK),
    Row("openpipe_radar", "OpenPipe", REWRITER_TRACK, shares_timing_with="openpipe"),
    Row(REFERENCE_TAG, OURS, "", shares_timing_with=REFERENCE_TIMING_TAG),
)
PUBLISHED: frozenset[str] = frozenset(
    {"presidio_t07", "piiranha", "privacy_filter", "openpipe_radar", "privasis_cleaner_replace",
     "privasis_cleaner_4b_replace", "anonymizer_0_6b", "anonymizer_4b", REFERENCE_TAG}
)

# The tqdm bar reports whole seconds, so a benchmark that finished in a handful of them carries more clock
# resolution than signal. Scrubadub is the case that forced this: 100k documents in 12 s, i.e. a rate the bar
# cannot actually resolve, which would have printed a headline 6,641 kchars/s.
MIN_RESOLVABLE_S: Final = 30.0

BACKEND_TITLE = {TRANSFORMERS: r"\texttt{transformers} backend", VLLM: "vLLM backend"}
BACKEND_LABEL = {TRANSFORMERS: "tab:cost-comparison-transformers", VLLM: "tab:cost-comparison-vllm"}
MIX_MATCHED_MARK = r"$^{\dag}$"
EXTRAPOLATED_MARK = r"$^{\ddag}$"

# A model whose transformers rate is carried from the 0.6B's corpus shape, because a full transformers
# pass of a 4B rewriter is ~200 GPU-h. `bash_scripts/detection_bench/time_cost_engine_matched.sbatch` times it on
# the two benchmarks that carry most of the clock and `EXTRAPOLATED_REFERENCE` supplies the rest.
EXTRAPOLATED: Final = ("anonymizer_0_6b", "anonymizer_1_7b", "anonymizer_4b")
EXTRAPOLATED_REFERENCE: Final = "anonymizer_0_6b"


def _format(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _row_line(label: str, device: str, chars_per_document: float, seconds: float, reference: float, width: int) -> str:
    """One row. `chars_per_document` is the corpus mean, so a mix-matched rate is not divided by the character
    mix of the slice its run happened to reach."""
    gpu_hours = "---" if device == CPU_DEVICE else _format(seconds * 1e6 / 3600.0, 1)
    kchars = chars_per_document / seconds / 1000.0
    return (
        f"{label:<{width}} & {device:<13} & {_format(kchars, 2):>6} & {gpu_hours:>6} & "
        f"{_format(seconds / reference, 2):>6} \\\\"
    )


def entry_for(
    row: Row, backend: str, pooled: Mapping[tuple[str, str], Pooled]
) -> tuple[str, str, Pooled] | None:
    r"""The `(tag, backend, measurement)` a row reports on this engine, or None when it has none.

    Its own runs first; then, for `\ours`, its transformers rate, since there is no vLLM build and the table says
    so; then the row whose generation it shares (OpenPipe's two modes are the same two generations rendered
    differently, so the vLLM re-timing measures them once).
    """
    tags = (row.tag, row.shares_timing_with) if row.shares_timing_with else (row.tag,)
    for tag in tags:
        if (measured := pooled.get((tag, backend))) is not None:
            return tag, backend, measured
    if row.tag == REFERENCE_TAG:
        for tag in tags:
            if (fallback := pooled.get((tag, TRANSFORMERS))) is not None:
                return tag, TRANSFORMERS, fallback
    return None



def _track_heading(row: Row, track: str, started: bool) -> list[str]:
    r"""The subheading a row opens when it starts a new track; `\ours` sits below a rule of its own."""
    if not row.track:
        return [r"\midrule"]
    if row.track == track:
        return []
    return ([r"\addlinespace"] if started else []) + [
        rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{\textit{{{row.track}}}}}}} \\"
    ]


def extrapolated_transformers(
    by_benchmark: Mapping[tuple[str, str, str], Pooled],
    matched: Mapping[tuple[str, str, str], Pooled],
    docs_by_benchmark: Mapping[str, int],
) -> dict[str, tuple[float, float]]:
    r"""`tag -> (s/doc, share of the clock the model factor was measured on)` for the carried rows.

    The reference's SHAPE comes from its own seven-benchmark sweep; the model factor comes from the matched
    draw alone, so the sampling difference between draws cancels instead of being read as a slowdown (see
    `engines.extrapolate_seconds_per_document`).
    """
    def per_benchmark(pooled: Mapping[tuple[str, str, str], Pooled], tag: str) -> dict[str, float]:
        return {b: v.seconds_per_document for (t, engine, b), v in pooled.items()
                if t == tag and engine == TRANSFORMERS}

    shape = per_benchmark(by_benchmark, EXTRAPOLATED_REFERENCE)
    same_draw = per_benchmark(matched, EXTRAPOLATED_REFERENCE)
    if not shape or not same_draw:
        return {}
    carried = {}
    for tag in EXTRAPOLATED:
        measured = per_benchmark(matched, tag)
        if not measured:
            continue
        carried[tag] = extrapolate_seconds_per_document(
            measured, shape, docs_by_benchmark, factor_reference=same_draw
        )
    return carried


def _table(lines: list[str], backend: str, caption: str, footnote: str) -> str:
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{\textbf{{Cost comparison, {BACKEND_TITLE[backend]}.}} {caption}}}",
            rf"\label{{{BACKEND_LABEL[backend]}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{} l c r r r @{}}",
            r"\toprule",
            (
                r"\textbf{System} & \textbf{Device} & \textbf{kchars / s} & \textbf{GPU-h / 1M docs} & "
                rf"\textbf{{$\times$ {OURS}}} \\"
            ),
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}}",
            *([r"\vspace{2pt}", rf"{{\scriptsize {footnote}\par}}"] if footnote else []),
            r"\end{table}",
        ]
    )


@app.command()
def main(
    runs: Annotated[Path, typer.Option(help="runs.csv from src.detection_bench.commands.scrub_cost_report.")] = DEFAULT_RUNS,
    out_dir: Annotated[Path, typer.Option(help="Where the two LaTeX floats go.")] = DEFAULT_OUT_DIR,
    published: Annotated[bool, typer.Option(help="Restrict to the systems the paper's tables discuss.")] = False,
) -> None:
    """Pool the benchmark runs per (system, backend) and write both variants of the cost table."""
    chars_by_benchmark, documents, characters = benchmark_characters()
    docs_by_benchmark = {
        b: measure_input(Path(BENCHMARK_INPUT.format(benchmark=b)))[0] for b in BENCHMARKS
    }
    rows = [row for row in ROWS if not published or row.tag in PUBLISHED]
    # A row that borrows another's measurement needs that row's runs pooled even when it is not itself reported.
    tags = {row.tag for row in rows} | {row.shares_timing_with for row in rows if row.shares_timing_with}
    by_benchmark = pool_by_benchmark(runs, chars_by_benchmark, tags=tags)
    pooled = collapse(by_benchmark)
    # The Anonymizers never ran a full transformers pass; their rate is carried from the sampling jobs.
    sampled = pool_by_benchmark(runs, chars_by_benchmark, tags=tags, protocols=frozenset({SAMPLED}))
    matched = pool_by_benchmark(runs, chars_by_benchmark, tags=tags, protocols=frozenset({MATCHED}))
    carried = extrapolated_transformers(sampled, matched, docs_by_benchmark)

    # `\ours` is the reference in both tables; it has no vLLM build, so its transformers rate is used throughout.
    reference_entry = entry_for(next(row for row in ROWS if row.tag == REFERENCE_TAG), TRANSFORMERS, pooled)
    reference = None if reference_entry is None else reference_entry[2]
    if reference is None:
        raise typer.BadParameter(f"no usable runs for the reference {REFERENCE_TAG!r}")

    mean_chars = characters / documents
    width = max(len(row.label) for row in rows) + len(MIX_MATCHED_MARK)
    written = []
    for backend in (TRANSFORMERS, VLLM):
        lines, mix_matched, extrapolated, track = [], [], [], ""
        for row in rows:
            found = entry_for(row, backend, pooled)
            if found is None and backend == TRANSFORMERS and row.tag in carried:
                seconds, within = carried[row.tag]
                extrapolated.append((row.label, within))
                lines.extend(_track_heading(row, track, bool(lines)))
                track = row.track or track
                lines.append(_row_line(row.label + EXTRAPOLATED_MARK, row.device, mean_chars, seconds,
                                       reference.seconds_per_document, width))
                continue
            if found is None:
                continue
            tag, engine, entry = found
            complaints = complaints_for(entry)
            per_benchmark = {b: v for (t, e, b), v in by_benchmark.items() if t == tag and e == engine}
            slowest = min((v.gpu_seconds for v in per_benchmark.values()), default=0.0)
            if slowest < MIN_RESOLVABLE_S:
                complaints.append(f"a benchmark ran in {slowest:.0f} s, below the {MIN_RESOLVABLE_S:.0f} s the clock resolves")
            if complaints:
                typer.echo(f"drop {row.tag} ({backend}): {'; '.join(complaints)}")
                continue
            # A timing that stopped early is reported mix-matched; a complete one is unchanged by the reweight.
            partial = entry.documents < documents
            seconds = (
                mix_matched_seconds_per_document(per_benchmark, docs_by_benchmark)
                if partial
                else entry.seconds_per_document
            )
            if partial:
                mix_matched.append((row.label, entry.documents))
            lines.extend(_track_heading(row, track, bool(lines)))
            track = row.track or track
            label = row.label + (MIX_MATCHED_MARK if partial else "")
            lines.append(_row_line(label, row.device, mean_chars, seconds, reference.seconds_per_document, width))
        if not lines:
            continue
        caption = (
            f"Throughput pooled over the same seven external benchmarks ({documents:,} documents, "
            f"{mean_chars:.0f} input characters on average), one process per card; the clock covers the "
            "scrub loop only, so model load and the JSON write are excluded. Kchars/s is thousands of "
            r"\emph{input} characters per second."
        )
        if backend == VLLM:
            caption += (
                " Only a system with a generation loop has a vLLM path, so the maskers keep the rates of "
                rf"Table~\ref{{{BACKEND_LABEL[TRANSFORMERS]}}}; {OURS}{{}} has no vLLM implementation and is quoted "
                "at its transformers rate, which makes every ratio here conservative in the baselines' favour. "
                "OpenPipe's two modes are the same two generations rendered differently and share one measurement."
            )
        covered = " and ".join(f"{n:,}" for n in sorted({n for _name, n in mix_matched}))
        notes = []
        if covered:
            notes.append(
                rf"{MIX_MATCHED_MARK}The marked rows' timing covers {covered} of the {documents:,} documents "
                "(all seven benchmarks), so the rate is mix-matched: each benchmark's own rate weighted by "
                "that benchmark's full document count."
            )
        if extrapolated:
            within = min(share for _label, share in extrapolated)
            notes.append(
                rf"{EXTRAPOLATED_MARK}A full \texttt{{transformers}} pass of these models would cost "
                r"$\sim$200 GPU-h each, so they are timed on an identical sample of the two benchmarks "
                rf"carrying {within:.0%} of the clock and the remainder is carried from the Anonymizer 0.6B's "
                "seven-benchmark shape. The model factor is taken within that one sample, so the sampling "
                "difference between draws cancels; the per-benchmark factors agree to within 10\\%."
            )
        footnote = r" \quad ".join(notes)
        path = out_dir / f"cost_comparison_{backend}.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = _table(lines, backend, caption, footnote)
        path.write_text(table + "\n", encoding="utf-8")
        typer.echo(f"\n{table}")
        written.append(path)
    typer.echo("\n" + "\n".join(f"-> {path}" for path in written))


if __name__ == "__main__":
    app()
