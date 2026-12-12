"""Rebuild the member / non-member splits of the Long Stories (Short) treatments.

Writes, per treatment ``<t>`` of :data:`~.treatments.TREATMENTS`::

    SPLITS_ROOT/<t>/text_pretrain_members.json       [{"user_id", "text"}, ...]
    SPLITS_ROOT/<t>/text_pretrain_non_members.json
    SPLITS_ROOT/<t>/pii_floor_injected.json          floored scrubber outputs and their masked twins
    SPLITS_ROOT/<t>/split_stats.json | masking_stats.json | random_stats.json

Inputs: the unscrubbed stories and the scrubber outputs under SCRUBBED_ROOT, and
the story profiles (masked twins and random counterparts only). A derived
treatment reads its base's split, so build bases first (the default order does).

    python -m src.edit_regen.leakage.data.build_splits                          # every paper treatment
    python -m src.edit_regen.leakage.data.build_splits --group appx_c8          # Tab. 14 ablations
    python -m src.edit_regen.leakage.data.build_splits --treatments scenario0 presidio random_presidio
    python -m src.edit_regen.leakage.data.build_splits --compare-root /storage1/antoni/multimodal_memorization/nemotron
    python -m src.edit_regen.leakage.data.build_splits --list

``--compare-root`` builds in memory and compares every record with an existing
copy of the splits (the source repo's ``nemotron/``) instead of writing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..paths import PROFILES_PATH, SCRUBBED_ROOT, SPLITS_ROOT
from .splits import (
    FLOOR_MANIFEST,
    HALVES,
    MASK,
    SPLIT_FILES,
    Halves,
    build_original_split,
    build_random_split,
    build_scrubbed_split,
    check_same_users,
    floor_manifest,
    load_split,
    mask_from_rewritten,
    read_json,
    read_records,
    write_json,
    write_split,
)
from .treatments import (
    FLOOR_DOCS_PER_HALF,
    GROUPS,
    RANDOM_MIN_LEAKS,
    SOURCE_STORIES,
    SPLIT_SEED,
    TREATMENTS,
    TREATMENTS_BY_NAME,
    Treatment,
)


class Builder:
    """Builds treatments into ``splits_root``, caching the inputs shared between them."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.splits_root: Path = args.splits_root
        self.scrubbed_root: Path = args.scrubbed_root
        self._stories: list[dict[str, Any]] | None = None
        self._profiles: dict[str, Any] | None = None
        self._built: dict[str, Halves] = {}

    # Shared inputs -----------------------------------------------------------

    @property
    def stories(self) -> list[dict[str, Any]]:
        if self._stories is None:
            self._stories = read_records(self.args.stories)
        return self._stories

    @property
    def profiles(self) -> dict[str, Any]:
        if self._profiles is None:
            self._profiles = read_json(self.args.profiles)
        return self._profiles

    def split(self, name: str) -> Halves:
        """A treatment's split: built in this run, else read from ``--compare-root`` or ``splits_root``."""
        if name not in self._built:
            self._built[name] = load_split((self.args.compare_root or self.splits_root) / name)
        return self._built[name]

    @property
    def original(self) -> Halves:
        return self.split("scenario0")

    def floor(self) -> dict[str, Any]:
        return floor_manifest(
            self.original, self.args.floor_docs, self.args.seed, str(self.splits_root / "scenario0")
        )

    # Recipes -----------------------------------------------------------------

    def build(self, treatment: Treatment) -> tuple[Halves, dict[str, Any]]:
        """``(halves, side files)``: the split and ``{file name: JSON}`` to write beside it."""
        recipes = {
            "original": self._build_original,
            "scrubbed": self._build_scrubbed,
            "masked": self._build_masked,
            "random": self._build_random,
        }
        if treatment.kind not in recipes:
            raise ValueError(f"Unknown treatment kind {treatment.kind!r}")
        return recipes[treatment.kind](treatment)

    def _build_original(self, treatment: Treatment) -> tuple[Halves, dict[str, Any]]:
        return build_original_split(self.stories, self.args.seed), {}

    def _build_scrubbed(self, treatment: Treatment) -> tuple[Halves, dict[str, Any]]:
        source = self.scrubbed_root / treatment.source
        floor = self.floor() if treatment.floor else None
        halves, stats = build_scrubbed_split(read_records(source), self.original, floor=floor)
        files: dict[str, Any] = {
            "split_stats.json": {
                "source": str(source),
                "original_split_dir": str(self.splits_root / "scenario0"),
                "pii_floor": FLOOR_MANIFEST if floor else None,
                **stats,
            }
        }
        if floor:
            files[FLOOR_MANIFEST] = floor
        return halves, files

    def _build_masked(self, treatment: Treatment) -> tuple[Halves, dict[str, Any]]:
        halves, stats = mask_from_rewritten(self.original, self.split(treatment.base), self.profiles)
        files: dict[str, Any] = {
            "masking_stats.json": {
                "original_dir": str(self.splits_root / "scenario0"),
                "rewritten_dir": str(self.splits_root / treatment.base),
                "mask": MASK,
                "stats": stats,
            }
        }
        # The rewritten base's floor documents are original, hence unmasked here: same manifest.
        if TREATMENTS_BY_NAME[treatment.base].floor:
            files[FLOOR_MANIFEST] = self.floor()
        return halves, files

    def _build_random(self, treatment: Treatment) -> tuple[Halves, dict[str, Any]]:
        templates = {story["user_id"]: story["template"] for story in self.stories}
        halves, report = build_random_split(
            self.split(treatment.base),
            templates,
            self.profiles,
            min_leaks=self.args.min_leaks,
            seed=self.args.seed,
        )
        return halves, {"random_stats.json": {"reference_dir": str(self.splits_root / treatment.base),
                                              "real_docs_reference_to_random": report}}  # fmt: skip

    def run(self, treatment: Treatment) -> bool:
        halves, files = self.build(treatment)
        if treatment.kind != "original":
            check_same_users(halves, self.original, treatment.name)
        self._built[treatment.name] = halves
        counts = " ".join(f"{half}={len(halves[half])}" for half in HALVES)
        if self.args.compare_root is not None:
            return compare(treatment.name, halves, self.args.compare_root / treatment.name, counts)
        out_dir = self.splits_root / treatment.name
        write_split(out_dir, halves)
        for file_name, payload in files.items():
            if file_name == FLOOR_MANIFEST:
                (out_dir / file_name).write_text(json.dumps(payload, indent=1), encoding="utf-8")
            else:
                write_json(out_dir / file_name, payload)
        print(f"[{treatment.name}] {counts} -> {out_dir} ({', '.join(files) or 'no side files'})")
        return True


def compare(name: str, halves: Halves, reference_dir: Path, counts: str) -> bool:
    """Compare a built split with an existing copy, record by record."""
    ok = True
    for half in HALVES:
        path = reference_dir / SPLIT_FILES[half]
        if not path.is_file():
            print(f"[{name}] {half}: no reference at {path}")
            ok = False
            continue
        reference = read_json(path)
        same = sum(a == b for a, b in zip(halves[half], reference))
        if same != len(reference) or len(reference) != len(halves[half]):
            ok = False
        print(f"[{name}] {half}: {same}/{len(reference)} records identical (built {len(halves[half])})")
    reference_floor = reference_dir / FLOOR_MANIFEST
    if reference_floor.is_file():
        print(f"[{name}] reference has {FLOOR_MANIFEST}")
    print(f"[{name}] {'OK' if ok else 'DIFFERS'} ({counts})")
    return ok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--treatments", nargs="+", choices=list(TREATMENTS_BY_NAME), help="Build only these.")
    selection.add_argument("--group", choices=[*GROUPS, "all"], default="paper", help="Default: paper.")
    parser.add_argument("--list", action="store_true", help="List the treatments and exit.")
    parser.add_argument("--splits-root", type=Path, default=SPLITS_ROOT)
    parser.add_argument("--scrubbed-root", type=Path, default=SCRUBBED_ROOT)
    parser.add_argument("--stories", type=Path, default=SOURCE_STORIES)
    parser.add_argument("--profiles", type=Path, default=PROFILES_PATH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="Story-ID split, floor and random seed.")
    parser.add_argument("--floor-docs", type=int, default=FLOOR_DOCS_PER_HALF, help="PII floor per half.")
    parser.add_argument("--min-leaks", type=int, default=RANDOM_MIN_LEAKS, help="Random-selection floor (both halves).")
    parser.add_argument("--compare-root", type=Path, default=None, help="Compare with existing splits; write nothing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.list:
        for treatment in TREATMENTS:
            origin = treatment.source or f"<- {treatment.base}"
            floor = " +floor" if treatment.floor else ""
            print(f"{treatment.name:58s} {treatment.group:8s} {treatment.kind:9s} {origin}{floor}  # {treatment.paper}")
        return
    if args.treatments:
        selected = [TREATMENTS_BY_NAME[name] for name in args.treatments]
        selected.sort(key=TREATMENTS.index)
    else:
        selected = [t for t in TREATMENTS if args.group == "all" or t.group == args.group]
    builder = Builder(args)
    results = {treatment.name: builder.run(treatment) for treatment in selected}
    if args.compare_root is not None:
        differing = [name for name, ok in results.items() if not ok]
        print("all identical" if not differing else f"differing: {differing}")
        if differing:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
