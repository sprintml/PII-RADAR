"""The corpus-wide e-mail contention pass: rebuild every address and settle who gets which handle.

Only `email`, `email_canonical` and `provenance.email` change; every other column is copied through
and the addresses are rebuilt from the names already in the files, so no record's identity moves.

Why a separate pass rather than part of the build: `emails` samples each local part's shape from the
distribution `pii_quality.email_patterns` measured on real pairs, and roughly a quarter of that
mass sits on shapes which reduce a person to one short token. A family name is shared by thousands
of records in a country, so sampling the reference faithfully produces duplicates. A real provider
gives `celestine@yahoo.com` to whoever asks first and everybody after that becomes `celestine88`;
the digits in the real distribution *are* the record of that contention. Resolving it needs a view
of the whole column, which a shard does not have.

Three stages, and only the middle one is serial: **plan** (per shard) rebuilds each record's stem
and the digit run its decoration asked for, returned as arrays; **allocate** (central) groups by
stem-and-domain and hands each member the first run in its own ladder nobody else took; **write**
(per shard) re-derives the stem, attaches the allocated digits and rewrites both formats. A stem is
alphabetic and separators only, never digits, so `stem + digits` splits back apart. Both the report-only
and the writing run end in a score against the measured real-world shape distribution.
"""

from __future__ import annotations

import collections
import gzip
import json
import multiprocessing as mp
import os
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from ..common.text import ascii_name_token
from ..pii_quality import email_patterns as patterns
from . import emails
from .build import offsets_for
from .render import canonical_field, render
from .resources import Resources
from .rng import derive_seed
from .writer import JSONL_DIR, MANIFEST_FILE, PARQUET_DIR, rows_table, shard_stem, write_jsonl, write_manifest
from .writer import write_parquet

Echo = Callable[[str], None]
PLAN_COLUMNS = ("profile_id", "region", "given_name", "last_name", "date_of_birth_canonical", "email_canonical")
EMAIL_FIELD = "email"
MAX_DIGIT_WIDTH = 8
# Shards are strides through the index space, so the first few are a representative sample of the whole set.
REPORT_SHARDS = 8
DIGITS_PREFIX = "email_digits"
PLAN_DTYPES = (
    ("stem_hash", np.uint64), ("born", np.uint32), ("unique", np.uint32), ("digit_value", np.uint32),
    ("digit_width", np.uint8), ("present", bool),
)

# Set once per worker process by the pool initializer: forking the pack readers is cheaper than
# shipping them through a pickle on every task.
_CONTEXT: dict[str, object] = {}


def _initialize(root: str, pack: str, seed: int, num_shards: int) -> None:
    manifest = json.loads((Path(root) / MANIFEST_FILE).read_text(encoding="utf-8"))
    offsets = offsets_for(manifest["count_by_region"])
    _CONTEXT.update(
        root=Path(root),
        mix=Resources(Path(pack)).email_mix(),
        seed=seed,
        num_shards=num_shards,
        start_by_region={region: start for region, (start, _count) in offsets.items()},
    )


def _global_index(profile_id: str, region: str) -> int:
    """Where this record sits in the global index space, from its country's block and its position."""
    return _CONTEXT["start_by_region"][region] + int(profile_id.rpartition("_")[2])  # type: ignore[index]


def _plan_for(
    profile_id: str, region: str, given: str, family: str, dob: str, domain: str
) -> emails.LocalPartPlan | None:
    """The plan for one record, or None when its name folds to no ASCII at all."""
    given_token, family_token = ascii_name_token(given), ascii_name_token(family)
    if not given_token or not family_token:
        return None
    mix: emails.EmailMix = _CONTEXT["mix"]  # type: ignore[assignment]
    return emails.plan_local_part(
        profile_id,
        given=given_token,
        family=family_token,
        born=date.fromisoformat(dob),
        unique=emails.uniquifier(_global_index(profile_id, region), seed=_CONTEXT["seed"]),
        mix=mix,
        cell=mix.cell(region, domain),
    )


def _read_rows(paths: Sequence[Path | str], columns: Sequence[str]) -> list[tuple]:
    table = ds.dataset([str(path) for path in paths], format="parquet").to_table(columns=list(columns))
    return list(zip(*(table.column(name).to_pylist() for name in columns), strict=True))


def _digits(value: int, width: int) -> str:
    return f"{value:0{width}d}" if width else ""


def plan_shard(shard_index: int) -> tuple[int, dict[str, np.ndarray]]:
    """Stage one: everything the allocator needs from one shard, as fixed-width arrays."""
    root, num_shards = _CONTEXT["root"], _CONTEXT["num_shards"]
    path = root / PARQUET_DIR / f"{shard_stem(shard_index, num_shards)}.parquet"  # type: ignore[operator]
    rows = _read_rows([path], PLAN_COLUMNS)
    out = {name: np.zeros(len(rows), dtype=dtype) for name, dtype in PLAN_DTYPES}
    for offset, (profile_id, region, given, family, dob, old_email) in enumerate(rows):
        # The pass rests on a shard's rows being the global indices `range(shard, total, num_shards)` in
        # order (`build.build_shard`); a record's own id says where it belongs, so the two are checked.
        expected = shard_index + offset * num_shards  # type: ignore[operator]
        if _global_index(profile_id, region) != expected:
            raise ValueError(
                f"{profile_id} sits at row {offset} of shard {shard_index}, which is global index {expected}, "
                f"but its id resolves to {_global_index(profile_id, region)}"
            )
        if not old_email:
            continue
        domain = old_email.rpartition("@")[2]
        plan = _plan_for(profile_id, region, given, family, dob, domain)
        if plan is None:
            continue
        out["present"][offset] = True
        out["stem_hash"][offset] = derive_seed("email-stem", plan.stem, domain)
        out["born"][offset] = plan.born.year * 10_000 + plan.born.month * 100 + plan.born.day
        out["unique"][offset] = plan.unique
        out["digit_value"][offset] = int(plan.sampled_digits or 0)
        out["digit_width"][offset] = len(plan.sampled_digits)
    return shard_index, out


def allocate(planned: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, collections.Counter]:
    """Stage two: give every contending record the first digit run nobody else in its group took.

    Groups are walked in ascending global index, so the record that would have been first in the
    file keeps the address it drew and the later ones move, the arrival order a provider would see.
    """
    present = np.flatnonzero(planned["present"])
    order = present[np.argsort(planned["stem_hash"][present], kind="stable")]
    boundaries = np.flatnonzero(np.diff(planned["stem_hash"][order])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))
    chosen_value = planned["digit_value"].copy()
    chosen_width = planned["digit_width"].copy()
    escalated_by_size: collections.Counter = collections.Counter()
    for start, end in zip(starts, ends, strict=True):
        if end - start == 1:
            continue
        taken: set[str] = set()
        for index in order[start:end]:
            born = int(planned["born"][index])
            plan = emails.LocalPartPlan(
                stem="",
                shape="",
                sampled_digits=_digits(int(chosen_value[index]), int(chosen_width[index])),
                born=date(born // 10_000, born // 100 % 100, born % 100),
                unique=int(planned["unique"][index]),
            )
            candidate = next(candidate for candidate in plan.options() if candidate not in taken)
            taken.add(candidate)
            if candidate != plan.sampled_digits:
                escalated_by_size[min(int(end - start), 10)] += 1
            chosen_value[index] = int(candidate or 0)
            chosen_width[index] = len(candidate)
    return chosen_value, chosen_width, escalated_by_size


def write_shard(args: tuple[int, str]) -> int:
    """Stage three: rewrite one shard's two files, beside the old ones, with the allocated addresses."""
    shard_index, digits_prefix = args
    root, num_shards, seed = _CONTEXT["root"], _CONTEXT["num_shards"], _CONTEXT["seed"]
    stem = shard_stem(shard_index, num_shards)  # type: ignore[arg-type]
    # Memory-mapped once per worker rather than per task, or every task re-reads the same allocation file.
    if "digits" not in _CONTEXT:
        _CONTEXT["digits"] = tuple(np.load(f"{digits_prefix}.{part}.npy", mmap_mode="r") for part in ("value", "width"))
    all_values, all_widths = _CONTEXT["digits"]  # type: ignore[misc]
    values = np.asarray(all_values[shard_index::num_shards])
    widths = np.asarray(all_widths[shard_index::num_shards])

    changed = 0
    rows: list[dict[str, object]] = []
    with gzip.open(root / JSONL_DIR / f"{stem}.jsonl.gz", "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for offset, line in enumerate(handle):
            row = json.loads(line)
            canonical = row.get(canonical_field(EMAIL_FIELD))
            plan = None
            if canonical:
                domain = canonical.rpartition("@")[2]
                given, family, dob = row["given_name"], row["last_name"], row[canonical_field("date_of_birth")]
                plan = _plan_for(row["profile_id"], row["region"], given, family, dob, domain)
            if plan is None:
                row[EMAIL_FIELD] = row[canonical_field(EMAIL_FIELD)] = None
                row["provenance"][EMAIL_FIELD] = "absent:no_ascii_name"
            else:
                address = f"{plan.assemble(_digits(int(values[offset]), int(widths[offset])))}@{domain}"
                row[canonical_field(EMAIL_FIELD)] = address
                row[EMAIL_FIELD] = render(
                    EMAIL_FIELD, address, profile_id=row["profile_id"], region=row["region"], seed=seed
                )
                row["provenance"][EMAIL_FIELD] = emails.provenance_for(plan.shape)
                changed += 1
            # The map is stored sorted, as the build stores it.
            row["provenance"] = dict(sorted(row["provenance"].items()))
            rows.append(row)
    for name in (JSONL_DIR, PARQUET_DIR):
        (root / f"{name}.new").mkdir(parents=True, exist_ok=True)  # type: ignore[operator]
    write_jsonl(root / f"{JSONL_DIR}.new" / f"{stem}.jsonl.gz", rows)  # type: ignore[operator]
    write_parquet(rows_table(rows), root / f"{PARQUET_DIR}.new" / f"{stem}.parquet")  # type: ignore[operator]
    return changed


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


def _planned_report(
    root: Path, num_shards: int, values: np.ndarray, widths: np.ndarray, limit: int
) -> dict[str, object]:
    """Score the addresses the allocator settled on, without writing anything."""
    pairs: list[tuple[str, str]] = []
    for shard_index in range(min(REPORT_SHARDS, num_shards)):
        path = root / PARQUET_DIR / f"{shard_stem(shard_index, num_shards)}.parquet"
        for offset, (profile_id, region, given, family, dob, old_email, name) in enumerate(
            _read_rows([path], (*PLAN_COLUMNS, "name_canonical"))
        ):
            if not old_email:
                continue
            plan = _plan_for(profile_id, region, given, family, dob, old_email.rpartition("@")[2])
            if plan is None:
                continue
            global_index = shard_index + offset * num_shards
            digits = _digits(int(values[global_index]), int(widths[global_index]))
            pairs.append((name, f"{plan.assemble(digits)}@{old_email.rpartition('@')[2]}"))
            if len(pairs) >= limit:
                return classify_pairs(pairs)
    return classify_pairs(pairs)


def _print_report(measured: dict[str, object], echo: Echo) -> None:
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    n = int(measured["n"])  # type: ignore[arg-type]
    reference = patterns.slice_shapes(patterns.load_reference()["shape"], None, patterns.FREEMAIL)  # type: ignore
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


def rewrite(
    root: Path, pack: Path, *, workers: int, write: bool, sample: int, keep_suffix: str, echo: Echo = print
) -> None:
    """Rebuild every address, resolve contention, and score the result against the reference."""
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    total, num_shards, seed = manifest["n_records"], manifest["num_shards"], manifest["seed"]
    echo(f"{total:,} records across {num_shards} shards, seed {seed}")

    pool_args = (str(root), str(pack), seed, num_shards)
    # The parent rebuilds plans too, for the allocator's report; the workers get their own copy.
    _initialize(*pool_args)
    started = time.time()
    planned = {name: np.zeros(total, dtype=dtype) for name, dtype in PLAN_DTYPES}
    with mp.Pool(workers, initializer=_initialize, initargs=pool_args) as pool:
        for shard_index, arrays in pool.imap_unordered(plan_shard, range(num_shards), chunksize=4):
            for name, values in arrays.items():
                planned[name][shard_index::num_shards] = values
    n_present = int(planned["present"].sum())
    echo(f"planned {n_present:,} addresses in {time.time() - started:.0f}s")

    started = time.time()
    chosen_value, chosen_width, escalated_by_size = allocate(planned)
    escalated = sum(escalated_by_size.values())
    echo(
        f"allocated in {time.time() - started:.0f}s: {escalated:,} records "
        f"({escalated / max(n_present, 1):.2%}) moved off the digits their decoration drew"
    )
    echo("\ndigit widths after allocation")
    widths = chosen_width[planned["present"]]
    for width in range(MAX_DIGIT_WIDTH + 1):
        share = float((widths == width).mean())
        if share:
            echo(f"  {width} digits: {share:7.2%}")
    if escalated_by_size:
        echo("escalations by contended-group size")
        for size, count in sorted(escalated_by_size.items()):
            echo(f"  group of {size if size < 10 else '10+':>3}: {count:>9,}")

    if not write:
        echo("\n--report-only: nothing written. Scoring the addresses that would be written.")
        _print_report(_planned_report(root, num_shards, chosen_value, chosen_width, sample), echo)
        return

    digits_prefix = root / DIGITS_PREFIX
    np.save(f"{digits_prefix}.value.npy", chosen_value)
    np.save(f"{digits_prefix}.width.npy", chosen_width)
    started = time.time()
    written = 0
    with mp.Pool(workers, initializer=_initialize, initargs=pool_args) as pool:
        tasks = [(index, str(digits_prefix)) for index in range(num_shards)]
        for changed in pool.imap_unordered(write_shard, tasks, chunksize=4):
            written += changed
    echo(f"rewrote {written:,} addresses across {num_shards} shards in {time.time() - started:.0f}s")

    # Move the rewritten directories into place, keeping the previous ones beside them.
    for name in (JSONL_DIR, PARQUET_DIR):
        kept = root / f"_{name}{keep_suffix}"
        if kept.exists():
            shutil.rmtree(kept)
        os.rename(root / name, kept)
        os.rename(root / f"{name}.new", root / name)
        echo(f"swapped {name}/ into place; previous kept at {kept.name}/")
    for suffix in (".value.npy", ".width.npy"):
        Path(f"{digits_prefix}{suffix}").unlink()

    # Classify the addresses as written.
    paths = sorted(str(p) for p in (root / PARQUET_DIR).glob("*.parquet"))[:REPORT_SHARDS]
    written_pairs = _read_rows(paths, ("name_canonical", "email_canonical"))
    measured = classify_pairs([(name, address) for name, address in written_pairs if address][:sample])
    _print_report(measured, echo)
    # The build's own `status_counts` are left alone; the summary flags them as stale.
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    reference = patterns.slice_shapes(patterns.load_reference()["shape"], None, patterns.FREEMAIL)  # type: ignore
    manifest["email_rewrite"] = {
        "addresses": n_present,
        "escalated_for_contention": escalated,
        "shape_share": {shape: count / int(measured["n"]) for shape, count in shapes.most_common()},  # type: ignore
        "jensen_shannon_vs_real_freemail": patterns.jensen_shannon(shapes, reference),
        "support_coverage": patterns.support_coverage(shapes, reference),
        "note": "status_counts predate this pass and are stale for EMAIL spans",
    }
    write_manifest(root / MANIFEST_FILE, manifest)
