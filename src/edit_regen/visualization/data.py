"""What every reader shares: the strategy and corpus vocabulary, the detection rates and the live-file cache.

x of every figure is the recorded detection TPR of ``mia_detection.yaml``,
keyed by corpus, PII type and scrubber, because one scrubber removes a
different share of each corpus. Every rate is floored at a 1% FNR, since the
corpus keeps at least 1% of every PII type.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[3]
DETECTION_RATES = REPO / "config/visualization/mia_detection.yaml"

# The unscrubbed arm, whose models saw every PII and carry the denominator of every gain.
BASELINE_STRATEGY = "scenario0"
# `privasis_cleaner` is the producer's second spelling of the cleaner the rate file calls `privasis`.
STRATEGY_ALIASES = {
    "privasis_cleaner": "privasis",
    "privasis_cleaner_masked": "privasis_masked",
}
# A rewriter's masked twin masks the spans the rewriter detected instead of
# rewriting them, so it is read at the rewriter's own detection rate.
MASKED_SUFFIX = "_masked"
MIN_FNR_PCT = 1.0
# A scrubber removes a different share of each corpus, so a rate is keyed by the
# corpus a model trained on, which the producer puts first in every model name.
# long_stories is the paper's Long Stories (Short); long_stories_{gpt,claude,qwen} are its
# documents whose story template GPT, Claude or Qwen wrote: the same models, attacked and
# rated on that share alone.
CORPORA = ("long_stories", "long_stories_gpt", "long_stories_claude", "long_stories_qwen")
# The corpus names of data written before the rename (the source repo called the corpus
# "nemotron"). The copies under outputs/leakage/results are relabelled; the story-source
# split (outputs/plot_data/{informia,extraction}/*_by_source) lives outside the repository and keeps
# the old labels, so the readers still map them.
LEGACY_CORPORA = {
    "nemotron": "long_stories",
    "nemotron_gpt": "long_stories_gpt",
    "nemotron_claude": "long_stories_claude",
    "nemotron_qwen": "long_stories_qwen",
}
# A visual's two layers: the treatment drawn, and an optional reference read against it.
TREATMENT, REFERENCE = "treatment", "reference"
# The two halves of a gain: the unscrubbed models attacked on a scrubber's
# leftover PII (the denominator), and the scrubbed models on their own.
HALVES = ("unscrubbed", "scrubbed")


class DataError(ValueError):
    """An absent, ambiguous, changed or incompatible evaluation artifact."""


def corpus(name):
    """A corpus under its current name (a legacy name mapped, any other verbatim)."""
    return LEGACY_CORPORA.get(name, name)


def strategy(name):
    """A scrubber under the rate file's spelling."""
    return STRATEGY_ALIASES.get(name, name)


def stamp(path):
    """What changes when a file is rewritten: its size, mtime and ctime; None when it is missing."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def parse_detection_rates(raw):
    """The recorded measurements: one row per corpus, PII type and scrubber, floored at the FNR."""
    document = yaml.safe_load(raw)
    if document.get("version") != 1:
        raise DataError("Expected detection-rate file version 1")
    if unknown := set(document["rates"]) - set(CORPORA):
        raise DataError(f"Detection rates are keyed by corpus first; unknown: {sorted(unknown)}")
    frame = pd.DataFrame(
        [
            {"corpus": corpus, "pii_type": pii, "strategy": strategy(name), "detection_pct": 100 * rate}
            for corpus, types in document["rates"].items()
            for pii, values in types.items()
            for name, rate in values.items()
        ]
    )
    if not frame.detection_pct.between(0, 100).all():
        raise DataError("Detection TPR must be in [0, 1]")
    frame["detection_pct"] = frame.detection_pct.clip(upper=100 - MIN_FNR_PCT)
    return frame


def with_detection(frame, rates):
    """``frame`` joined to its detection rates by corpus, strategy and PII type.

    A missing measurement keeps a known rate, and a masked twin takes its
    rewriter's rate, since it masks the spans the rewriter detected.
    """
    rates = rates.rename(columns={"strategy": "rated"})
    return (
        frame.assign(rated=frame.strategy.str.removesuffix(MASKED_SUFFIX))
        .merge(rates, on=["corpus", "rated", "pii_type"], how="left", validate="many_to_one")
        .drop(columns="rated")
    )


def select(frame, column, selection):
    """Rows whose ``column`` is selected: every row for "all", or a list every name of which is present."""
    if selection == "all":
        return frame
    if not isinstance(selection, (list, tuple)) or not selection or len(set(selection)) != len(selection):
        raise ValueError(f"{column} selection must be 'all' or a nonempty unique list")
    if missing := set(selection) - set(frame[column]):
        raise DataError(f"Unavailable {column} selections: {sorted(missing)}")
    return frame[frame[column].isin(selection)]


class LiveFiles:
    """Stamp-invalidated reads of live inputs under ``root``, for notebooks and the watch loop.

    A parse is reused while the file's size, mtime and ctime are unchanged, so a
    render of several visuals parses each input once and a watcher sees a
    rewrite on its next tick. Every reader is one of these.
    """

    def __init__(self, root, *, detection_rates=DETECTION_RATES):
        self.root = Path(root).absolute()
        self.detection_rates = Path(detection_rates).absolute()
        self._cache = {}
        self._watched = set()

    def read(self, relative, parse):
        path = self.root / relative
        self._watched.add(path)
        before = stamp(path)
        cached = self._cache.get(path)
        if cached is None or cached[0] != before:
            raw = path.read_bytes()
            if before is None or stamp(path) != before:
                raise DataError(f"Input changed while reading: {path}; retry")
            cached = self._cache[path] = (before, parse(raw))
        return cached[1]

    def detection(self):
        return self.read(self.detection_rates, parse_detection_rates)

    def watch_stamp(self):
        """Stamps of every path read so far, None where one is missing."""
        return tuple((str(path), stamp(path)) for path in sorted(self._watched))
