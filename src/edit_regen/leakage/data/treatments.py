"""The Long Stories (Short) treatments of the paper and how each split is built.

A treatment ``<t>`` lives in ``SPLITS_ROOT/<t>/`` and is registered as the dataset
strategy ``long_stories_<t>`` (the source repo called the corpus ``nemotron``; its paths below keep that name).
Kinds:

``original``  scenario0, the control: unscrubbed stories, seed-123 story-ID split.
``scrubbed``  a scrubber's output JSONL under SCRUBBED_ROOT (``scrubbed_text``),
              scenario0's halves and order, optionally the 100-per-half PII floor.
``masked``    the masked twin of a rewritten treatment (``base``): the original
              stories with every profile value the rewriter replaced -> ``[MASKED]``.
``random``    the random-selection counterpart of ``base`` (Sec. 3.2).

Treatments are listed in build order: a derived treatment follows its base.
The source paths of each are in the ``source`` comments; all were checked to be
rebuilt byte-identically from these recipes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..paths import PROFILES_PATH, SCRUBBED_ROOT

CORPUS = "long_stories"
# Unscrubbed stories: [{"user_id", "template", "text"}] (source: nemotron/rewritten/nemotron_english.json).
SOURCE_STORIES = SCRUBBED_ROOT / "long_stories_english.json"
# Story profiles, {user_id: profile}: paths.PROFILES_PATH (source: /storage4/scronion/profiles/nemotron.json).
SPLIT_SEED = 123
FLOOR_DOCS_PER_HALF = 100
RANDOM_MIN_LEAKS = 200

Kind = Literal["original", "scrubbed", "masked", "random"]


@dataclass(frozen=True)
class Treatment:
    name: str
    kind: Kind
    paper: str
    """Where the paper uses it."""
    source: str | None = None
    """``scrubbed``: file name under SCRUBBED_ROOT; ``original``: the stories file."""
    base: str | None = None
    """``masked`` / ``random``: the treatment it is derived from."""
    floor: bool = False
    """``scrubbed``: plant the PII floor (and write ``pii_floor_injected.json``)."""
    group: str = "paper"
    """``paper``: Sec. 3 / Sec. 5.4 / Tab. 1; ``appx_c8``: Tab. 14's replacement ablations."""

    @property
    def strategy(self) -> str:
        return f"{CORPUS}_{self.name}"


def _scrubbed(name: str, paper: str, *, floor: bool = True, group: str = "paper", source: str | None = None):
    return Treatment(name, "scrubbed", paper, source=source or f"long_stories_english.{name}.jsonl", floor=floor, group=group)


_RANDOMIZED = (
    "presidio",
    "piiranha",
    "privacy_filter",
    "openpipe",
    "openpipe_regen",
    "privasis_cleaner",
    "privasis_cleaner_4b",
    "anonymizer_4b",
)

_C8 = {
    "consistent_replace": "Tab. 14: Profile pool, consistent, oracle",
    "presidio_type_errors": "Tab. 14: Profile pool, consistent, types classified with Presidio",
    "mixed_replace": "Tab. 14: Profile pool, inconsistent, oracle",
    "faker_replace": "Tab. 14: Faker, inconsistent, oracle",
    "faker_profiles_incons_mail": "Tab. 14: Faker, inconsistent, oracle + diverse domains (candidate)",
    "faker_profiles_work_email_incons_mail": "Tab. 14: Faker, inconsistent, oracle + diverse domains (candidate)",
    "faker_better_profiles": "Tab. 14: Faker, consistent, oracle + diverse domains (candidate)",
    "faker_better_profiles_with_company_emails": "Tab. 14: Faker, consistent, oracle + diverse domains (candidate)",
}

TREATMENTS: tuple[Treatment, ...] = (
    Treatment("scenario0", "original", "control (no scrubbing), every figure", source=SOURCE_STORIES.name),
    # Masking scrubbers (Fig. 2, Fig. 6).
    _scrubbed("presidio", "Presidio (score threshold 0.7)", source="long_stories_english.presidio_t07.jsonl"),
    # The source split was built without the floor; kept so.
    _scrubbed("piiranha", "Piiranha", floor=False),
    _scrubbed("privacy_filter", "OPF"),
    _scrubbed("openpipe", "OpenPipe (Mask in Tab. 1 / Fig. 6)"),
    # Rewriting scrubbers (Fig. 2, Tab. 1 Rewrite, Fig. 6).
    _scrubbed("openpipe_regen", "OpenPipe (Rewrite in Tab. 1 / Fig. 6)"),
    _scrubbed("privasis_cleaner", "Privasis Cl. 0.6B (Rewrite)"),
    _scrubbed("privasis_cleaner_4b", "Privasis Cl. 4B (Rewrite)"),
    _scrubbed("anonymizer_4b", "Anonymizer 4B (Rewrite)"),
    # Masked twins of the rewriters (Tab. 1 Mask). The Privasis twins are pii_masker's
    # scripts/mask_rewriter_edits.py outputs (every region the rewriter edited -> [MASKED]).
    _scrubbed("privasis_cleaner_masked", "Privasis Cl. 0.6B (Mask)"),
    _scrubbed("privasis_cleaner_4b_masked", "Privasis Cl. 4B (Mask)"),
    Treatment("anonymizer_4b_masked", "masked", "Anonymizer 4B (Mask)", base="anonymizer_4b"),
    # PII-RADAR (Sec. 5.4, Fig. 6; Tab. 14 default row) and its masked twin (Fig. 6 "PII-RADAR Mask").
    _scrubbed("regen_new_better", "PII-RADAR"),
    Treatment("regen_new_better_masked", "masked", "PII-RADAR Mask", base="regen_new_better"),
    # Random selection (Fig. 2 grey markers, Sec. 3.2).
    *(Treatment(f"random_{name}", "random", f"random selection matching {name}", base=name) for name in _RANDOMIZED),
    # Appx. C.8 replacement ablations: PII-RADAR's spans, other values (pii_masker's
    # build_story_replacement_controls outputs, source dir ReGen/iclr_rebuttal/).
    *(_scrubbed(f"regen_new_better_{variant}", paper, group="appx_c8") for variant, paper in _C8.items()),
)

TREATMENTS_BY_NAME = {treatment.name: treatment for treatment in TREATMENTS}
GROUPS = tuple(dict.fromkeys(treatment.group for treatment in TREATMENTS))
