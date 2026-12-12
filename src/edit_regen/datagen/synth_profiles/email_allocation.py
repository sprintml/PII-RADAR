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
alphabetic and separators only, never digits, so `stem + digits` splits back apart.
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
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..common.text import ascii_name_token
from ..pii_quality import email_patterns as patterns
from . import emails
from .render import canonical_field, render
from .resources import Resources
from .rng import derive_seed
from .writer import (
    JSONL_DIR,
    PARQUET_COMPRESSION,
    PARQUET_DIR,
    arrow_schema,
    column_names,
)

PLAN_COLUMNS = ("profile_id", "region", "given_name", "last_name", "date_of_birth_canonical", "email_canonical")
EMAIL_FIELD = "email"
NO_ASCII_PROVENANCE = "absent:no_ascii_name"
MAX_DIGIT_WIDTH = 8
# Shards are strides through the index space, so the first few are a representative sample of the whole set.
REPORT_SHARDS = 8
MANIFEST_FILE = "manifest.json"
DIGITS_PREFIX = "email_digits"

Echo = Callable[[str], None]

# Set once per worker process by the pool initializer: forking the pack readers is cheaper than
# shipping them through a pickle on every task.
_CONTEXT: dict[str, object] = {}


def _initialise(root: str, pack: str, seed: int, num_shards: int, total: int) -> None:
    resources = Resources(Path(pack))
    manifest = json.loads((Path(root) / MANIFEST_FILE).read_text(encoding="utf-8"))
    start_by_region: dict[str, int] = {}
    cursor = 0
    for region in sorted(manifest["count_by_region"]):
        start_by_region[region] = cursor
        cursor += manifest["count_by_region"][region]
    _CONTEXT.update(
        root=Path(root),
        mix=resources.email_mix(),
        seed=seed,
        num_shards=num_shards,
        total=total,
        start_by_region=start_by_region,
    )


def _shard_stem(shard_index: int, num_shards: int) -> str:
    return f"part-{shard_index:05d}-of-{num_shards:05d}"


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


def _empty_plan(n: int) -> dict[str, np.ndarray]:
    return {
        "stem_hash": np.zeros(n, dtype=np.uint64),
        "born": np.zeros(n, dtype=np.uint32),
        "unique": np.zeros(n, dtype=np.uint32),
        "digit_value": np.zeros(n, dtype=np.uint32),
        "digit_width": np.zeros(n, dtype=np.uint8),
        "present": np.zeros(n, dtype=bool),
    }


def plan_shard(shard_index: int) -> tuple[int, dict[str, np.ndarray]]:
    """Stage one: everything the allocator needs from one shard, as fixed-width arrays."""
    root, num_shards = _CONTEXT["root"], _CONTEXT["num_shards"]
    path = root / PARQUET_DIR / f"{_shard_stem(shard_index, num_shards)}.parquet"  # type: ignore[operator]
    table = ds.dataset([str(path)], format="parquet").to_table(columns=list(PLAN_COLUMNS))
    rows = list(zip(*(table.column(name).to_pylist() for name in PLAN_COLUMNS), strict=True))

    out = _empty_plan(len(rows))
    for offset, (profile_id, region, given, family, dob, old_email) in enumerate(rows):
        # The pass rests on a shard's rows being the global indices `range(shard, total, num_shards)` in
        # order (`build.shard_indices`); a record's own id says where it belongs, so the two are checked.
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


def _date_from_int(packed: int) -> date:
    return date(packed // 10_000, packed // 100 % 100, packed % 100)


def allocate(planned: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, collections.Counter]:
    """Stage two: give every contending record the first digit run nobody else in its group took.

    Groups are walked in ascending global index, so the record that would have been first in the
    file keeps the address it drew and the later ones move, the arrival order a provider would see.
    """
    present = np.flatnonzero(planned["present"])
    order = present[np.argsort(planned["stem_hash"][present], kind="stable")]
    grouped = planned["stem_hash"][order]
    boundaries = np.flatnonzero(np.diff(grouped)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))

    chosen_value = planned["digit_value"].copy()
    chosen_width = planned["digit_width"].copy()
    escalated_by_size: collections.Counter = collections.Counter()

    born_all, unique_all = planned["born"], planned["unique"]
    for start, end in zip(starts, ends, strict=True):
        if end - start == 1:
            continue
        taken: set[str] = set()
        for index in order[start:end]:
            width = int(chosen_width[index])
            plan = emails.LocalPartPlan(
                stem="",
                shape="",
                sampled_digits=f"{int(chosen_value[index]):0{width}d}" if width else "",
                born=_date_from_int(int(born_all[index])),
                unique=int(unique_all[index]),
            )
            for candidate in plan.options():
                if candidate not in taken:
                    taken.add(candidate)
                    if candidate != plan.sampled_digits:
                        escalated_by_size[min(int(end - start), 10)] += 1
                    chosen_value[index] = int(candidate or 0)
                    chosen_width[index] = len(candidate)
                    break
    return chosen_value, chosen_width, escalated_by_size


def write_shard(args: tuple[int, str]) -> tuple[int, int, collections.Counter]:
    """Stage three: rewrite one shard's two files with the allocated addresses."""
    shard_index, digits_prefix = args
    root, num_shards, seed = _CONTEXT["root"], _CONTEXT["num_shards"], _CONTEXT["seed"]
    stem = _shard_stem(shard_index, num_shards)  # type: ignore[arg-type]

    # Memory-mapped once per worker rather than per task, or every task re-reads the same allocation file.
    if "digits" not in _CONTEXT:
        _CONTEXT["digits"] = (
            np.load(f"{digits_prefix}.value.npy", mmap_mode="r"),
            np.load(f"{digits_prefix}.width.npy", mmap_mode="r"),
        )
    all_values, all_widths = _CONTEXT["digits"]  # type: ignore[misc]
    values = np.asarray(all_values[shard_index::num_shards])
    widths = np.asarray(all_widths[shard_index::num_shards])

    shapes: collections.Counter = collections.Counter()
    changed = 0
    rows: list[dict[str, object]] = []
    with gzip.open(root / JSONL_DIR / f"{stem}.jsonl.gz", "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for offset, line in enumerate(handle):
            row = json.loads(line)
            canonical = row.get(canonical_field(EMAIL_FIELD))
            plan = None
            if canonical:
                domain = canonical.rpartition("@")[2]
                plan = _plan_for(
                    row["profile_id"],
                    row["region"],
                    row["given_name"],
                    row["last_name"],
                    row[canonical_field("date_of_birth")],
                    domain,
                )
            if plan is None:
                row[EMAIL_FIELD] = None
                row[canonical_field(EMAIL_FIELD)] = None
                row["provenance"][EMAIL_FIELD] = NO_ASCII_PROVENANCE
            else:
                width = int(widths[offset])
                address = f"{plan.assemble(f'{int(values[offset]):0{width}d}' if width else '')}@{domain}"
                row[canonical_field(EMAIL_FIELD)] = address
                row[EMAIL_FIELD] = render(
                    EMAIL_FIELD, address, profile_id=row["profile_id"], region=row["region"], seed=seed
                )
                row["provenance"][EMAIL_FIELD] = emails.provenance_for(plan.shape)
                shapes[plan.shape] += 1
                changed += 1
            rows.append(row)

    _write_both(root, stem, rows)  # type: ignore[arg-type]
    return shard_index, changed, shapes


def _write_both(root: Path, stem: str, rows: list[dict[str, object]]) -> None:
    """Write the shard's two new files beside the old ones, in the writer's own formats."""
    jsonl_dir = root / f"{JSONL_DIR}.new"
    parquet_dir = root / f"{PARQUET_DIR}.new"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(jsonl_dir / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")

    columns = {
        name: pa.array([row.get(name) for row in rows], pa.string())
        for name in column_names()
        if name != "provenance"
    }
    columns["provenance"] = pa.array(
        [sorted((row.get("provenance") or {}).items()) for row in rows],  # type: ignore[union-attr]
        pa.map_(pa.string(), pa.string()),
    )
    pq.write_table(
        pa.table({name: columns[name] for name in column_names()}, schema=arrow_schema()),
        parquet_dir / f"{stem}.parquet",
        compression=PARQUET_COMPRESSION,
        use_dictionary=True,
    )


# --- reporting ------------------------------------------------------------------------------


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


def _reference_shapes(domain_class: str) -> dict[str, float]:
    reference = patterns.load_reference()
    return patterns.slice_shapes(reference["shape"], None, domain_class)  # type: ignore[index]


def print_report(measured: dict[str, object], echo: Echo) -> None:
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    n = int(measured["n"])  # type: ignore[arg-type]
    reference = _reference_shapes(patterns.FREEMAIL)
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


def _planned_report(
    root: Path, num_shards: int, values: np.ndarray, widths: np.ndarray, limit: int
) -> dict[str, object]:
    """Score the addresses the allocator settled on, without writing anything."""
    wanted = [*PLAN_COLUMNS, "name_canonical"]
    pairs: list[tuple[str, str]] = []
    for shard_index in range(min(REPORT_SHARDS, num_shards)):
        stem = _shard_stem(shard_index, num_shards)
        table = ds.dataset([str(root / PARQUET_DIR / f"{stem}.parquet")], format="parquet").to_table(columns=wanted)
        columns = [table.column(name).to_pylist() for name in wanted]
        for offset, (profile_id, region, given, family, dob, old_email, name) in enumerate(
            zip(*columns, strict=True)
        ):
            if not old_email:
                continue
            plan = _plan_for(profile_id, region, given, family, dob, old_email.rpartition("@")[2])
            if plan is None:
                continue
            global_index = shard_index + offset * num_shards
            width = int(widths[global_index])
            digits = f"{int(values[global_index]):0{width}d}" if width else ""
            pairs.append((name, f"{plan.assemble(digits)}@{old_email.rpartition('@')[2]}"))
            if len(pairs) >= limit:
                break
        if len(pairs) >= limit:
            break
    return classify_pairs(pairs)


def _print_contention(
    planned: dict[str, np.ndarray], chosen_width: np.ndarray, escalated_by_size: collections.Counter, echo: Echo
) -> None:
    widths = chosen_width[planned["present"]]
    echo("\ndigit widths after allocation")
    for width in range(MAX_DIGIT_WIDTH + 1):
        share = float((widths == width).mean())
        if share:
            echo(f"  {width} digits: {share:7.2%}")
    if escalated_by_size:
        echo("escalations by contended-group size")
        for size, count in sorted(escalated_by_size.items()):
            label = f"{size}" if size < 10 else "10+"
            echo(f"  group of {label:>3}: {count:>9,}")


def _swap(root: Path, keep_suffix: str, echo: Echo) -> None:
    """Move the rewritten directories into place, keeping the previous ones beside them."""
    for name in (JSONL_DIR, PARQUET_DIR):
        current, fresh = root / name, root / f"{name}.new"
        kept = root / f"_{name}{keep_suffix}"
        if kept.exists():
            shutil.rmtree(kept)
        os.rename(current, kept)
        os.rename(fresh, current)
        echo(f"swapped {name}/ into place; previous kept at {kept.name}/")


def _record_in_manifest(
    root: Path, manifest: dict[str, object], measured: dict[str, object], *, escalated: int, n_present: int
) -> None:
    """Note the rewrite in the manifest; the build's own `status_counts` are left alone and flagged as stale."""
    shapes: collections.Counter = measured["shapes"]  # type: ignore[assignment]
    reference = _reference_shapes(patterns.FREEMAIL)
    manifest["email_rewrite"] = {
        "addresses": n_present,
        "escalated_for_contention": escalated,
        "shape_share": {shape: count / int(measured["n"]) for shape, count in shapes.most_common()},  # type: ignore[arg-type]
        "jensen_shannon_vs_real_freemail": patterns.jensen_shannon(shapes, reference),
        "support_coverage": patterns.support_coverage(shapes, reference),
        "note": "status_counts predate this pass and are stale for EMAIL spans",
    }
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")


def rewrite(
    root: Path,
    pack: Path,
    *,
    workers: int,
    write: bool,
    sample: int,
    keep_suffix: str,
    echo: Echo = print,
) -> None:
    """Rebuild every address, resolve contention, and score the result against the reference."""
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    total, num_shards, seed = manifest["n_records"], manifest["num_shards"], manifest["seed"]
    echo(f"{total:,} records across {num_shards} shards, seed {seed}")

    pool_args = (str(root), str(pack), seed, num_shards, total)
    # The parent rebuilds plans too, for the allocator's report; the workers get their own copy.
    _initialise(*pool_args)
    started = time.time()
    planned = _empty_plan(total)
    with mp.Pool(workers, initializer=_initialise, initargs=pool_args) as pool:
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
    _print_contention(planned, chosen_width, escalated_by_size, echo)

    if not write:
        echo("\n--report-only: nothing written. Scoring the addresses that would be written.")
        print_report(_planned_report(root, num_shards, chosen_value, chosen_width, sample), echo)
        return

    digits_prefix = root / DIGITS_PREFIX
    np.save(f"{digits_prefix}.value.npy", chosen_value)
    np.save(f"{digits_prefix}.width.npy", chosen_width)
    started = time.time()
    written = 0
    shapes: collections.Counter = collections.Counter()
    with mp.Pool(workers, initializer=_initialise, initargs=pool_args) as pool:
        tasks = [(index, str(digits_prefix)) for index in range(num_shards)]
        for _index, changed, shard_shapes in pool.imap_unordered(write_shard, tasks, chunksize=4):
            written += changed
            shapes.update(shard_shapes)
    echo(f"rewrote {written:,} addresses across {num_shards} shards in {time.time() - started:.0f}s")

    _swap(root, keep_suffix, echo)
    for suffix in (".value.npy", ".width.npy"):
        Path(f"{digits_prefix}{suffix}").unlink()

    measured = report_on(sorted(str(p) for p in (root / PARQUET_DIR).glob("*.parquet"))[:REPORT_SHARDS], sample)
    print_report(measured, echo)
    _record_in_manifest(root, manifest, measured, escalated=escalated, n_present=n_present)
