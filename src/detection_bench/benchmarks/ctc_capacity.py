"""Does a replacement fit into the CTC frames its span gets?

PII-RADAR writes a replacement through CTC (connectionist temporal classification). Each flagged source token is
expanded into K frames ("frames per token", `upsample_factor` in the export's `config.json`; PII-RADAR uses 10). The
decoder merges repeated frames and drops blank frames, so a span of n source tokens can write at most n * K frames'
worth of output. A replacement of L tokens needs L frames, plus one blank frame between every two equal neighbouring
tokens (otherwise the merge would fuse them). A replacement that needs every frame of its span may have been cut short.

The check reads each run's replacement ledger (`radar_replacements`: the original span text and the text written in
its place), re-tokenizes both with the export's tokenizer, and reports per run:

- how many replacements use every frame of their span (possibly cut short);
- how many of the run's replacements would not fit into 3, 5 or 10 frames per token.

The second number, read on the 10-frame model, is the direct question behind the design choice: how much of what the
model writes at 10 frames per token would a smaller budget cut off.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
from tokenizers import Tokenizer

from src.radar.hub.releases import EXPORTS

from ..common.paths import REPO_ROOT

# Where `src.radar.hub.export` writes revision `<name>` (`outputs/hub/PII-RADAR-<name>`), under this repository's root.
EXPORTS_DIR: Final = REPO_ROOT / EXPORTS
CONFIG_FILE: Final = "config.json"
TOKENIZER_FILE: Final = "tokenizer.json"
FRAMES_KEY: Final = "upsample_factor"
LEDGER_KEY: Final = "radar_replacements"
ORIGINAL_KEY: Final = "original"
REPLACEMENT_KEY: Final = "replacement"
# The frame budgets the ablation compares: the two ablations and PII-RADAR's own.
FRAME_BUDGETS: Final = (3, 5, 10)
ABLATION_PREFIX: Final = "radar_abl_"
CHECKPOINT_PREFIX: Final = "radar_ckpts_"
CHECKPOINT_EXPORT: Final = "PII-RADAR-radar_ckpts"


@dataclass(frozen=True)
class SpanFit:
    """One replaced span: its length in source tokens, and the tokens and CTC frames its replacement needs."""

    benchmark: str
    source_tokens: int
    replacement_tokens: int
    frames_needed: int


def export_dir(system: str, exports_dir: Path = EXPORTS_DIR) -> Path:
    """The export a scrub tag was written with; refuses tags this check does not know."""
    if system.startswith(ABLATION_PREFIX):
        path = exports_dir / f"PII-RADAR-abl_{system.removeprefix(ABLATION_PREFIX)}"
    elif system.startswith(CHECKPOINT_PREFIX):
        path = exports_dir / CHECKPOINT_EXPORT
    else:
        raise ValueError(f"No known export for scrub tag {system!r}")
    if not path.is_dir():
        raise FileNotFoundError(f"Export of {system!r} not found: {path}")
    return path


def frames_per_token(export: Path) -> int:
    """The export's CTC frames per source token, read from its config."""
    config = json.loads((export / CONFIG_FILE).read_text())
    if FRAMES_KEY not in config:
        raise KeyError(f"{export / CONFIG_FILE} has no {FRAMES_KEY!r}")
    return int(config[FRAMES_KEY])


def ctc_frames_needed(ids: Sequence[int]) -> int:
    """Frames CTC needs to write `ids`: one per token, plus one blank between equal neighbours."""
    repeats = sum(1 for previous, current in itertools.pairwise(ids) if previous == current)
    return len(ids) + repeats


def read_ledger(path: Path) -> list[tuple[str, str]]:
    """Every (original, replacement) pair of a scrubbed file's replacement ledger."""
    pairs = []
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if LEDGER_KEY not in record:
                raise KeyError(f"{path} has a record without {LEDGER_KEY!r}")
            # The scrubber stores the ledger as a JSON string inside the record.
            ledger = json.loads(record[LEDGER_KEY])
            pairs.extend((entry[ORIGINAL_KEY], entry[REPLACEMENT_KEY]) for entry in ledger)
    return pairs


def span_fits(pairs: Sequence[tuple[str, str]], tokenizer: Tokenizer, benchmark: str) -> list[SpanFit]:
    """The token and frame counts of each (original, replacement) pair."""
    originals = tokenizer.encode_batch([original for original, _ in pairs], add_special_tokens=False)
    replacements = tokenizer.encode_batch([replacement for _, replacement in pairs], add_special_tokens=False)
    return [
        SpanFit(benchmark, len(original.ids), len(replacement.ids), ctc_frames_needed(replacement.ids))
        for original, replacement in zip(originals, replacements, strict=True)
    ]


def system_fits(system: str, files_by_benchmark: Mapping[str, Path], tokenizer: Tokenizer) -> list[SpanFit]:
    """Every replaced span of one system over the given scrubbed files."""
    return [
        fit
        for benchmark, path in files_by_benchmark.items()
        for fit in span_fits(read_ledger(path), tokenizer, benchmark)
    ]


def fit_row(system: str, frames: int, fits: Sequence[SpanFit], budgets: Sequence[int] = FRAME_BUDGETS) -> dict:
    """One table row: how often a system's replacements fill their frames, and would overflow each budget.

    A span whose source re-tokenizes to no tokens has no frames and is left out, so the shares are over spans with
    at least one source token (the count of dropped spans is in the row).
    """
    kept = [fit for fit in fits if fit.source_tokens > 0]
    if not kept:
        raise ValueError(f"{system} has no replaced span with a source token")
    count = len(kept)
    row = {
        "system": system,
        "frames_per_token": frames,
        "spans": count,
        "spans_without_source_tokens": len(fits) - count,
        "mean_source_tokens": sum(fit.source_tokens for fit in kept) / count,
        "mean_replacement_tokens": sum(fit.replacement_tokens for fit in kept) / count,
        "share_using_every_frame": sum(fit.frames_needed >= frames * fit.source_tokens for fit in kept) / count,
    }
    row |= {
        f"share_too_long_for_{budget}": sum(fit.frames_needed > budget * fit.source_tokens for fit in kept) / count
        for budget in budgets
    }
    return row


def fit_table(rows: Iterable[Mapping]) -> pd.DataFrame:
    """The rows as one table, one system per row."""
    return pd.DataFrame(list(rows)).set_index("system")
