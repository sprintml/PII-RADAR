"""Collection, provenance, and checked joins for one lineage's evaluation bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO / "config/visualization/paper.yaml"
TABLES = (
    "route_summary",
    "field_accuracy",
    "field_diversity",
    "field_format",
    "field_format_templates",
    "validity",
    "posterior_summary",
    "posterior_coordinates",
    "retrieval",
    "per_profile",
    "examples",
)
POSTERIOR_TABLES = ("posterior_summary", "posterior_coordinates")
MEAN = "posterior_mean"
SHUFFLED = "shuffled_posterior_mean"
# A deterministic autoencoder is the zero-variance limit of the VAE: its code is
# the posterior mean and its mismatched-code control is the shuffled mean. Loading
# maps the autoencoder route names onto the VAE names so a lineage that changes
# objective is one series; the `variational` column records which stages are which.
ROUTE_ALIASES = {"deterministic": MEAN, "shuffled_deterministic": SHUFFLED}
DOWNSTREAM = ("dm", "regen")


class DataError(ValueError):
    """An absent, ambiguous, changed, or incompatible evaluation artifact."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read {path}: {exc}") from exc


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def stage_tables(manifest: dict) -> tuple[str, ...]:
    """Autoencoder evaluations write no posterior tables."""
    if manifest.get("variational", True):
        return TABLES
    return tuple(name for name in TABLES if name not in POSTERIOR_TABLES)


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    path = path.resolve()
    config = yaml.safe_load(path.read_text())
    if config.get("version") != 1:
        raise DataError("Expected visualization config version 1")
    config["config_path"] = path
    # An explicit repository_root permits moving the module's config elsewhere.
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root"):
        config[key] = (root / config[key]).resolve()
    config["repository_root"] = root
    stages = config["vae"]["stages"]
    epochs = [s["epoch"] for s in stages]
    if epochs != sorted(set(epochs)) or len({s["label"] for s in stages}) != len(stages):
        raise DataError("Stage labels must be unique; cumulative epochs strictly increasing")
    for s in stages:
        if Path(s["directory"]).name != s["directory"]:
            raise DataError("Stage directory must be one path component")
        s.setdefault("phase", s["label"])
        s.setdefault("tag", s["phase"])
    return config


def collect(config: dict, *, refresh: bool = False) -> dict:
    """Snapshot CSV/JSON inputs; no model weights, optimizer state, or large decodes.

    Hash every input before copying anything. Changed files require --refresh;
    identical re-collection is safe. The index is committed last, so a partial
    or externally modified snapshot is rejected by the renderer.
    """
    root, dest = config["repository_root"], config["data_root"]
    files: list[tuple[Path, Path]] = []
    probes = []
    for stage in config["vae"]["stages"]:
        for subset in config["subsets"]:
            source = root / stage["source"].format(subset=subset)
            target = Path("vae") / stage["directory"] / subset
            manifest = read_json(source / "manifest.json")
            if not manifest["checkpoint_sha256"].startswith(stage["checkpoint_prefix"]):
                raise DataError(f"Checkpoint binding mismatch: {source}")
            files.append((source / "manifest.json", target / "manifest.json"))
            files.extend(
                (source / "metrics" / f"{t}.csv", target / "metrics" / f"{t}.csv") for t in stage_tables(manifest)
            )
            if stage == config["vae"]["stages"][-1]:
                candidates = list((source / "decode").glob("*/retrieval-shard-*.arrow"))
                spec = manifest["decode_spec_id"]
                candidates = [p for p in candidates if spec.startswith(p.parent.name)]
                if len(candidates) != 1:
                    raise DataError(f"Expected one bound retrieval probe in {source}, got {candidates}")
                probes.append((candidates[0], target / "metrics/retrieval_matrix.csv"))
    for component in DOWNSTREAM:
        if component in config:
            files.append((root / config[component]["source"], Path(config[component]["file"])))
    files.extend(
        (root / name, Path("context") / Path(name).name) for name in config.get("context_sources", [])
    )
    index = {"version": 1, "files": [], "derived_files": []}
    for source, relative in files:
        if not source.is_file():
            raise DataError(f"Missing input: {source}")
        digest = sha256(source)
        target = dest / relative
        if target.exists() and sha256(target) != digest and not refresh:
            raise DataError(f"Snapshot changed: {target}. Use collect --refresh to update it explicitly.")
        index["files"].append(
            {
                "path": relative.as_posix(),
                "source": str(source),
                "sha256": digest,
                "bytes": source.stat().st_size,
            }
        )
    derived = []
    for source, relative in probes:
        import pyarrow as pa

        table = pa.ipc.open_file(source).read_all().to_pandas().sort_values("row")
        matrix = np.stack(table.value_cross_entropy)
        frame = pd.DataFrame(matrix, columns=[f"target_{i}" for i in range(len(matrix))])
        frame.insert(0, "source_index", table.source_index.to_numpy())
        frame.insert(0, "row", table.row.to_numpy())
        payload = frame.to_csv(index=False, float_format="%.17g").encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        target = dest / relative
        if target.exists() and sha256(target) != digest and not refresh:
            raise DataError(f"Snapshot changed: {target}. Use collect --refresh to update it explicitly.")
        derived.append((relative, payload, digest))
        index["derived_files"].append(
            {
                "path": relative.as_posix(),
                "source": str(source),
                "source_sha256": sha256(source),
                "sha256": digest,
                "transformation": "Arrow value_cross_entropy rows, sorted by row; no numerical transformation",
            }
        )
    # Preflight both copied and derived inputs before touching the snapshot.
    for source, relative in files:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha256(target) != sha256(source):
            temporary = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
    for relative, payload, digest in derived:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha256(target) != digest:
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
    write_json(dest / "bundle.json", index)
    return index


@dataclass
class Bundle:
    config: dict
    tables: dict[str, pd.DataFrame]
    manifests: dict[tuple[str, str], dict]
    index: dict
    dm: dict
    regen: dict
    validation: dict | None = None

    @property
    def stages(self) -> list[dict]:
        return self.config["vae"]["stages"]

    @property
    def epochs(self) -> list[int]:
        return [s["epoch"] for s in self.stages]

    @property
    def x(self) -> np.ndarray:
        """Plot positions: stage order, labelled with cumulative epochs by style.epoch_axis."""
        return np.arange(len(self.stages))

    @property
    def tags(self) -> list[str]:
        """Short per-stage phase tag, carried in the x tick labels by style.epoch_axis."""
        return [s["tag"] for s in self.stages]

    @property
    def phase_boundaries(self) -> list[int]:
        """Stage indices where the catalog phase changes."""
        return [i for i in range(1, len(self.stages)) if self.stages[i]["phase"] != self.stages[i - 1]["phase"]]

    @property
    def subsets(self) -> list[str]:
        return self.config["subsets"]

    @property
    def final(self) -> int:
        return self.epochs[-1]

    @property
    def fields(self) -> list[str]:
        return self.manifests[(self.stages[0]["label"], self.subsets[0])]["profile_keys"]

    @property
    def identifiers(self) -> list[str]:
        return self.manifests[(self.stages[0]["label"], self.subsets[0])]["metrics"]["scored_fields"]

    def is_variational(self, label: str) -> bool:
        return bool(self.manifests[(label, self.subsets[0])]["variational"])

    @property
    def variational_epochs(self) -> list[int]:
        return [s["epoch"] for s in self.stages if self.is_variational(s["label"])]

    @property
    def phases(self) -> list[tuple[str, list[int]]]:
        """Consecutive stages sharing a catalog phase name, in lineage order."""
        groups: list[tuple[str, list[int]]] = []
        for stage in self.stages:
            if groups and groups[-1][0] == stage["phase"]:
                groups[-1][1].append(stage["epoch"])
            else:
                groups.append((stage["phase"], [stage["epoch"]]))
        return groups

    def manifest(self, epoch: int | None = None, subset: str | None = None) -> dict:
        label = next(s["label"] for s in self.stages if s["epoch"] == (self.final if epoch is None else epoch))
        return self.manifests[(label, subset or self.subsets[0])]

    def select(self, table: str, **filters) -> pd.DataFrame:
        frame = self.tables[table]
        for column, value in filters.items():
            frame = frame.loc[frame[column].eq(value)]
        return frame

    def row(self, table: str, **filters) -> pd.Series:
        frame = self.select(table, **filters)
        if len(frame) != 1:
            raise DataError(f"Expected one {table} row for {filters}, got {len(frame)}")
        return frame.iloc[0]

    def field_matrix(
        self,
        table: str,
        metric: str,
        subset: str,
        *,
        fields=None,
        route=MEAN,
        relative=False,
        coverage=False,
    ) -> np.ndarray:
        fields = fields or self.identifiers
        data = self.select(table, subset=subset, route=route)
        values = (
            data.pivot(index="field", columns="epoch", values=metric)
            .reindex(index=fields, columns=self.epochs)
            .to_numpy(float)
        )
        if relative or coverage:
            target = (
                self.select(table, subset=subset, route="target")
                .pivot(index="field", columns="epoch", values=metric)
                .reindex(index=fields, columns=self.epochs)
                .to_numpy(float)
            )
            values = (
                np.divide(values, target, out=np.full_like(values, np.nan), where=target > 0)
                if relative
                else np.where(target > 0, values, np.nan)
            )
        return values


def load_bundle(config: dict, *, verify_hashes: bool = True) -> Bundle:
    root = config["data_root"]
    index = read_json(root / "bundle.json")
    indexed = {item["path"] for item in index["files"] + index["derived_files"]}
    if verify_hashes:
        for item in index["files"] + index["derived_files"]:
            path = root / item["path"]
            if not path.is_file() or sha256(path) != item["sha256"]:
                raise DataError(f"Snapshot integrity check failed: {path}; re-collect explicitly")
    tables = {name: [] for name in TABLES}
    manifests = {}
    for stage in config["vae"]["stages"]:
        for subset in config["subsets"]:
            directory = root / "vae" / stage["directory"] / subset
            manifest = read_json(directory / "manifest.json")
            if not manifest["checkpoint_sha256"].startswith(stage["checkpoint_prefix"]):
                raise DataError(f"Wrong checkpoint: {directory}")
            manifest["routes"] = [ROUTE_ALIASES.get(route, route) for route in manifest["routes"]]
            manifests[(stage["label"], subset)] = manifest
            for name in stage_tables(manifest):
                path = directory / "metrics" / f"{name}.csv"
                if path.relative_to(root).as_posix() not in indexed:
                    raise DataError(f"Unindexed table: {path}")
                frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=True)
                if frame.empty:
                    raise DataError(f"Empty table: {path}")
                if "route" in frame:
                    frame["route"] = frame["route"].replace(ROUTE_ALIASES)
                for key, value in (
                    ("stage", stage["label"]),
                    ("epoch", stage["epoch"]),
                    ("subset", subset),
                    ("variational", bool(manifest["variational"])),
                ):
                    frame.insert(0, key, value)
                tables[name].append(frame)
    downstream = {c: read_json(root / config[c]["file"]) if c in config else {} for c in DOWNSTREAM}
    bundle = Bundle(
        config,
        {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tables.items()},
        manifests,
        index,
        downstream["dm"],
        downstream["regen"],
    )
    bundle.validation = validate_bundle(bundle)
    return bundle


def validate_bundle(bundle: Bundle) -> dict:
    """Check protocol comparability, denominators, coverage, and cohort identity."""
    keys = {
        "route_summary": ["route"],
        "field_accuracy": ["route", "field"],
        "field_diversity": ["route", "source", "field"],
        "field_format": ["route", "source", "field"],
        "validity": ["route", "flag"],
        "posterior_coordinates": ["coordinate"],
        "per_profile": ["route", "source_index"],
        "examples": ["route", "global_row"],
    }
    for name, columns in keys.items():
        table = bundle.tables[name]
        if len(table) and table.duplicated(["stage", "subset", *columns]).any():
            raise DataError(f"Duplicate identities in {name}")
    profile_groups = dict(
        tuple(bundle.tables["per_profile"].groupby(["stage", "subset", "route"], sort=False))
    )
    for subset in bundle.subsets:
        first = bundle.manifests[(bundle.stages[0]["label"], subset)]
        previous_ids = None
        geometries = set()
        for stage in bundle.stages:
            args = {"stage": stage["label"], "subset": subset}
            manifest = bundle.manifests[(stage["label"], subset)]
            # Batch size only changes padding; the decode is one argmax pass either way.
            for key in (
                "profiles",
                "heldout_split_rows",
                "cache_manifest_sha256",
                "seed",
                "decoder_tokenizer",
                "profile_keys",
                "eval_tasks",
            ):
                if manifest[key] != first[key]:
                    raise DataError(f"Incompatible {key}: {args}")
            if not manifest["integrity"]["verified"]:
                raise DataError(f"Unverified run: {args}")
            routes = bundle.select("route_summary", **args)
            if (
                set(routes.route) != set(manifest["routes"])
                or not routes.profiles.eq(manifest["profiles"]).all()
            ):
                raise DataError(f"Incomplete routes: {args}")
            for route in manifest["routes"]:
                rows = profile_groups.get((stage["label"], subset, route))
                if rows is None:
                    raise DataError(f"Missing per-profile route: {args}, {route}")
                rows = rows.sort_values("source_index")
                ids = rows[["source_index", "source_id", "length"]].reset_index(drop=True)
                if len(rows) != manifest["profiles"] or (
                    previous_ids is not None and not ids.equals(previous_ids)
                ):
                    raise DataError(f"Cohort changed: {args}, {route}")
                previous_ids = ids
                summary = bundle.row("route_summary", **args, route=route)
                if rows.length.sum() != summary.tokens:
                    raise DataError(f"Token denominator mismatch: {args}, {route}")
                for metric in ("overall_accuracy", "ce_per_token"):
                    if not np.isclose(
                        np.average(rows[metric], weights=rows.length),
                        summary[metric],
                        atol=1e-8,
                        rtol=1e-7,
                    ):
                        raise DataError(f"Per-profile aggregate disagrees: {metric}, {args}, {route}")
                for table in ("field_format", "field_diversity"):
                    data = bundle.select(table, **args, route=route)
                    if set(data.field) != set(bundle.identifiers):
                        raise DataError(f"Missing identifier diagnostics: {table}, {args}, {route}")
                fields = bundle.select("field_accuracy", **args, route=route)
                if set(fields.field) != set(bundle.fields):
                    raise DataError(f"Missing field accuracy: {args}, {route}")
                if "value_accuracy" in summary and not np.isclose(
                    np.average(fields.value_accuracy, weights=fields.value_tokens),
                    summary.value_accuracy,
                    atol=1e-10,
                ):
                    raise DataError(f"Field-weighted value accuracy disagrees: {args}, {route}")
            for flag in ("parse_valid", "schema_valid", "complete_schema"):
                for route in manifest["routes"]:
                    record = bundle.row("validity", **args, route=route, flag=flag)
                    count = profile_groups[(stage["label"], subset, route)][flag].sum()
                    if count != record["count"] or not np.isclose(count / manifest["profiles"], record.rate):
                        raise DataError(f"Validity denominator mismatch: {args}, {route}, {flag}")
            if manifest["variational"]:
                geometries.add(tuple(manifest[key] for key in ("latent_dim", "latent_slots", "latent_width")))
                bundle.row("posterior_summary", **args)
                coordinate = bundle.select("posterior_coordinates", **args)
                if len(coordinate) != manifest["latent_dim"] or not np.allclose(
                    coordinate.aggregate_variance,
                    coordinate.mu_variance + coordinate.expected_sigma_squared,
                ):
                    raise DataError(f"Posterior geometry mismatch: {args}")
        if len(geometries) > 1:
            raise DataError(f"Incompatible latent geometry across variational stages: {subset}")
    for stage in bundle.stages:
        if (
            len(
                {bundle.manifests[(stage["label"], subset)]["checkpoint_sha256"] for subset in bundle.subsets}
            )
            != 1
        ):
            raise DataError(f"Subsets use different checkpoints at {stage['label']}")
    fmt = bundle.tables["field_format"]
    valid_checksum = fmt.dropna(subset=["checksum_checked", "checksum_valid_rate"])
    if (valid_checksum.checksum_checked > valid_checksum["values"]).any():
        raise DataError("Checksum denominator exceeds available values")
    for name in ("field_format", "field_diversity"):
        targets = bundle.select(name, route="target")
        numeric = targets.select_dtypes(include="number").columns.difference(["epoch"])
        for (_, field), group in targets.groupby(["subset", "field"]):
            if not np.allclose(group[numeric], group[numeric].iloc[0], equal_nan=True):
                raise DataError(f"Target cohort diagnostics changed in {name}: {field}")
    return {
        "evaluations": len(bundle.manifests),
        "stages": len(bundle.stages),
        "variational_stages": len(bundle.variational_epochs),
        "subsets": bundle.subsets,
        "routes": len(bundle.tables["route_summary"]),
        "profiles_per_evaluation": int(bundle.tables["route_summary"].profiles.iloc[0]),
        "per_profile_rows": len(bundle.tables["per_profile"]),
        "checks": [
            "input hashes",
            "checkpoint bindings",
            "compatible protocols",
            "unique row identities",
            "all routes and identifier fields",
            "matched cohorts",
            "token-weighted aggregates",
            "field-weighted value accuracy",
            "validity counts",
            "posterior variance identity",
            "checksum denominators",
            "stable targets",
        ],
    }
