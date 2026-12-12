"""Export a trained PII-RADAR run into the standalone Hub layout.

    python -m src.radar.hub.export --device cuda:0
    python -m src.radar.hub.export --revision lora_rank64 --device cuda:0
    python -m src.radar.hub.export --radar outputs/radar/<run>/model.pth --output outputs/hub/PII-RADAR-staging

The exporter re-serializes the training envelope (``model.pth``) into one
``model.safetensors`` next to ``config.json``, ``modeling_radar.py``, the model
card and the tokenizer, and records the absolute path of the 10M pool cache the
model samples profiles from.  By default it then verifies the exported model
against the training-time code.

A revision naming its checkpoints (``Release.checkpoints``: several snapshots
of one run, or its final ``model.pth`` alone) exports lighter:
``checkpoints/<name>.safetensors`` holds each checkpoint's trained tensors only
(LoRA adapters and heads), and the model loads the stock Qwen3 decoder under
whichever one it is asked for, so no merged copy of the decoder is written per
checkpoint.  Every checkpoint is verified.

What is exported is a *revision* of `releases.RELEASES`: the checkpoint, the
pool, the card and the output directory all come from that row, and each
`--flag` overrides one of them.  `config.json` records the revision under
``source_checkpoints``, so an export directory says which build it holds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

from src.radar.data.cache_utils import sha256_file
from src.radar.data.contracts import TEN_M_PROFILE_KEYS
from src.radar.data.profiles.serialization import PROFILE_PREFIX_SEPARATOR as TRAINED_PREFIX_SEPARATOR
from src.radar.hub.modeling_radar import (
    CHECKPOINT_DIRECTORY,
    PROFILE_FIELDS,
    PROFILE_PREFIX_SEPARATOR,
    RadarConfig,
    RadarModel,
)
from src.radar.hub.pool import POOL_SPLITS, POOL_SUBSETS, describe_pool, pool_for
from src.radar.hub.releases import DEFAULT_REVISION, RELEASES, Release, resolve
from src.radar.hub.sources import (
    PROFILE_CONDITIONED,
    load_radar,
    profile_fields_of,
    qwen_tokenizer_and_config,
    stock_qwen_state,
)
from src.radar.hub.verify import verify_checkpoints, verify_export

# The trained tensors of a LoRA model are its adapters and every tensor outside
# the decoder (``model.``): the heads.
ADAPTERS = ("lora_A", "lora_B")
# Envelope keys that may differ between checkpoints of one run.
PER_CHECKPOINT_KEYS = ("state_dict_sha256",)


def _check_modeling_constants() -> None:
    """The standalone modeling file restates what training renders; refuse it once the two drift apart."""
    if tuple(TEN_M_PROFILE_KEYS) != tuple(PROFILE_FIELDS):
        raise ValueError("modeling_radar.PROFILE_FIELDS drifted from TEN_M_PROFILE_KEYS")
    if PROFILE_PREFIX_SEPARATOR != TRAINED_PREFIX_SEPARATOR:
        raise ValueError("modeling_radar.PROFILE_PREFIX_SEPARATOR drifted from the one training joins profiles with")


def _is_trained(name: str) -> bool:
    return name.endswith(ADAPTERS) or not name.startswith("model.")


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def build_config(
    *,
    radar_metadata: dict[str, Any],
    llm_config: Qwen3Config,
    tokenizer: Any,
    pool: dict[str, Any] | None,
    profile_fields: tuple[str, ...],
    provenance: dict[str, Any],
) -> RadarConfig:
    """The exported config: the checkpoint's topology over the decoder's, closed by the tokenizer's PAD and EOS."""
    pad_token_id, eos_token_id = int(tokenizer.pad_token_id), int(tokenizer.eos_token_id)
    conditioned = PROFILE_CONDITIONED[radar_metadata["checkpoint_type"]]
    if int(radar_metadata["slot_token_id"]) != pad_token_id:
        raise ValueError("the CTC blank is expected to be PAD")
    if conditioned and int(radar_metadata["profile_separator_id"]) != eos_token_id:
        raise ValueError("the profile separator is expected to be EOS, which regenerate() closes profiles with")
    dense = radar_metadata["decoder_state"] == "merged_full"
    lora = radar_metadata.get("lora_topology") or {}
    if not dense and list(lora.get("targets", ())) != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError(f"unexpected LoRA targets {lora.get('targets')}")
    return RadarConfig(
        llm_config=llm_config,
        lora_rank=0 if dense else int(lora["rank"]),
        lora_alpha=0.0 if dense else float(lora["alpha"]),
        lora_targets=() if dense else tuple(lora["targets"]),
        attention_mode=str(radar_metadata["qwen_attention_mode"]),
        replacement_objective=str(radar_metadata["objective"]),
        upsample_factor=int(radar_metadata["upsample_factor"]),
        slot_token_id=int(radar_metadata["slot_token_id"]),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        profile_conditioned=conditioned,
        # An unconditioned row has no profile to close: EOS stands in, unread.
        profile_separator_id=int(radar_metadata["profile_separator_id"]) if conditioned else eos_token_id,
        copy_thr=0.5,
        profile_fields=profile_fields,
        # Absent from every checkpoint trained on one profile per prefix.
        prefix_profiles=int(radar_metadata.get("prefix_profiles", 1)),
        profile_pool_path=None if pool is None else pool["path"],
        profile_pool_subsets=POOL_SUBSETS,
        profile_pool_splits=POOL_SPLITS,
        source_checkpoints=provenance,
        dtype="bfloat16",
        attn_implementation="sdpa",
    )


def _provenance(
    release: Release, radar_metadata: dict[str, Any], pool: dict[str, Any] | None, weights: dict[str, Any]
) -> dict[str, Any]:
    """``config.source_checkpoints``: the revision, where its ``weights`` came from, and what they are."""
    return {
        "revision": release.revision,
        "revision_description": release.description,
        **weights,
        "radar_objective": radar_metadata["objective"],
        "radar_decoder_state": radar_metadata["decoder_state"],
        "radar_trainable_components": list(radar_metadata.get("trainable_components") or ()),
        # Adapters a dense checkpoint was merged from before full fine-tuning, if any.
        "radar_lora_topology": radar_metadata.get("lora_topology"),
        "qwen": {"repository": radar_metadata["base_model_name_or_path"], "revision": radar_metadata["qwen_revision"]},
        "profile_pool": pool,
    }


def assemble_state_dict(
    radar_metadata: dict[str, Any], radar_state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The dense decoder plus heads of a ``merged_full`` checkpoint, or stock Qwen3 plus adapters and heads."""
    radar_state = dict(radar_state)
    if radar_metadata["decoder_state"] == "merged_full":
        head = radar_state.pop("lm_head.weight", None)
        if head is None or not torch.equal(head, radar_state["model.embed_tokens.weight"]):
            raise ValueError("lm_head is untied from embed_tokens; the hub model decodes with the tied embedding")
        return radar_state
    assembled = stock_qwen_state(radar_metadata)
    for name, value in radar_state.items():
        if name in assembled:
            raise ValueError(f"PII-RADAR checkpoint overrides a frozen Qwen3 tensor: {name}")
        assembled[name] = value
    return assembled


def _load_assembled(model: torch.nn.Module, assembled: dict[str, torch.Tensor]) -> None:
    expected = model.state_dict()
    for name, value in assembled.items():
        if name not in expected:
            raise KeyError(f"assembled tensor {name} has no destination in {type(model).__name__}")
        if tuple(expected[name].shape) != tuple(value.shape):
            raise ValueError(f"shape mismatch for {name}: {tuple(value.shape)} vs {tuple(expected[name].shape)}")
    model.load_state_dict(assembled, strict=True)
    model.eval()


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def widen_to_directory(root: Path) -> None:
    """Give every file under ``root`` the reach of the directory holding it.

    `safetensors` opens its shards at mode 0600 whatever the umask is, so a shared
    export is otherwise left behind a permission only the user who ran it can open,
    while every other file in the same directory lands at the mode that directory
    hands out.  A file is made readable and writable wherever its directory is, never
    executable, and only ever widened: an already-open file keeps the mode it has.

    Directory modes are left alone.  A shared export root carries setgid and default
    ACLs, and `chmod` on a directory drops the setgid bit -- the very thing that makes
    the *next* write inherit the shared group.
    """
    for parent, _, names in os.walk(root):
        directory = Path(parent)
        wanted = stat.S_IMODE(directory.stat().st_mode) & 0o666
        for name in names:
            path = directory / name
            if path.is_symlink():
                continue
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode | wanted != mode:
                path.chmod(mode | wanted)


def _create(output: Path) -> None:
    # `outputs/hub/PII-RADAR-<revision>` is a symlink onto the shared disk on this cluster, and a
    # newly registered revision has the link before the directory behind it. `mkdir`
    # refuses a dangling symlink however `exist_ok` is set, so create what it points at.
    output.resolve().mkdir(parents=True, exist_ok=True)


def _finish(output: Path, config: RadarConfig, tokenizer, card: Path) -> None:
    """Write the config, the tokenizer and the model card beside the weights, then open every file up."""
    config.save_pretrained(output)
    tokenizer.save_pretrained(output)
    shutil.copyfile(card, output / "README.md")
    widen_to_directory(output)


def write_export(model, output: Path, tokenizer, card: Path) -> None:
    """Write config, weights, modeling file, model card and tokenizer into ``output``."""
    _create(output)
    type(model.config).register_for_auto_class()
    type(model).register_for_auto_class("AutoModel")
    model.save_pretrained(output, safe_serialization=True, max_shard_size="20GB")
    model.config.dtype = torch.bfloat16
    _finish(output, model.config, tokenizer, card)


def _targets(
    release: Release, pool_cache: str | Path | None, output: str | Path | None, card: str | Path | None
) -> tuple[str | Path, Path, Path]:
    """The pool, the output directory and the card: each the revision's own unless given."""
    pool_cache = release.pool if pool_cache is None else pool_cache
    card = release.card_path if card is None else Path(card)
    output = Path(release.directory if output is None else output)
    return pool_cache, output, card


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------


def export_radar(
    release: Release,
    *,
    radar_path: str | Path | None = None,
    pool_cache: str | Path | None = None,
    output: str | Path | None = None,
    card: str | Path | None = None,
) -> Path:
    """Write the standalone PII-RADAR directory for ``release`` and return its path.

    Every argument defaults to the revision's own row; an explicit one replaces
    it, which is how a run that is not registered yet gets staged. The exported
    config points at the pool cache by absolute path: the model samples its
    profile prefixes from that cache's Qwen renderings.
    """
    _check_modeling_constants()
    radar_path = release.checkpoint if radar_path is None else radar_path
    pool_cache, output, card = _targets(release, pool_cache, output, card)
    radar_metadata, radar_state = load_radar(radar_path)
    profile_fields = profile_fields_of(radar_path)
    pool = pool_for(radar_metadata, pool_cache, profile_fields)
    tokenizer, llm_config = qwen_tokenizer_and_config(radar_metadata)
    weights = {"radar_checkpoint": str(Path(radar_path).resolve()), "radar_sha256": sha256_file(radar_path)}
    config = build_config(
        radar_metadata=radar_metadata,
        llm_config=llm_config,
        tokenizer=tokenizer,
        pool=pool,
        profile_fields=profile_fields,
        provenance=_provenance(release, radar_metadata, pool, weights),
    )
    model = RadarModel(config).to(torch.bfloat16)
    for name, parameter in model.model.named_parameters():
        if name.endswith(ADAPTERS):
            parameter.data = parameter.data.float()
    _load_assembled(model, assemble_state_dict(radar_metadata, radar_state))
    write_export(model, output, tokenizer, card)
    print(f"exported {release.revision} to {output} ({describe_pool(pool)})")
    return output


def _named_checkpoints(release: Release) -> tuple[list[Path], list[str]]:
    """``release``'s checkpoints in training order, each named by its directory."""
    paths = release.checkpoint_paths
    if not paths:
        raise FileNotFoundError(f"no checkpoint matches {release.checkpoints!r} under {release.checkpoint.parent.parent}")
    names = [path.parent.name for path in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"checkpoint names collide: {names}")
    return paths, names


def _trained_shapes(config: RadarConfig) -> dict[str, tuple[int, ...]]:
    """The tensors a model built from ``config`` trains, by name, and their shapes."""
    with torch.device("meta"):
        probe = RadarModel(config)
    return {name: tuple(parameter.shape) for name, parameter in probe.named_parameters() if _is_trained(name)}


def _write_trained_tensors(
    path: Path, name: str, output: Path, *, identity: dict[str, Any], trained_shapes: dict, first: Path, rank: int
) -> dict[str, str]:
    """Write one checkpoint's trained tensors to ``checkpoints/<name>.safetensors`` and return its provenance.

    The checkpoint must be the model ``identity`` describes, up to its weights' hash.
    """
    metadata, state = load_radar(path)
    drift = {
        key: (metadata.get(key), identity.get(key))
        for key in set(metadata) | set(identity)
        if key not in PER_CHECKPOINT_KEYS and metadata.get(key) != identity.get(key)
    }
    if drift:
        raise ValueError(f"{path} is not the same model as {first} (found, expected): {drift}")
    if {key: tuple(value.shape) for key, value in state.items()} != trained_shapes:
        raise ValueError(f"{path} does not hold exactly the trained tensors of a {rank}-rank PII-RADAR model")
    # In the dtypes the full export stores them in: adapters in float32, everything else in bfloat16.
    tensors = {
        key: value.to(torch.float32 if key.endswith(ADAPTERS) else torch.bfloat16).contiguous()
        for key, value in state.items()
    }
    digest = sha256_file(path)
    save_file(
        tensors,
        str(output / CHECKPOINT_DIRECTORY / f"{name}.safetensors"),
        metadata={"checkpoint": name, "source": str(path.resolve()), "source_sha256": digest},
    )
    print(f"  {name}: {len(tensors)} trained tensors from {path}", flush=True)
    return {"radar_checkpoint": str(path.resolve()), "radar_sha256": digest}


def export_checkpoints(
    release: Release,
    *,
    pool_cache: str | Path | None = None,
    output: str | Path | None = None,
    card: str | Path | None = None,
) -> Path:
    """Write ``release``'s checkpoints as trained tensors over the stock decoder, and return the directory.

    Every checkpoint must be the same LoRA model -- one envelope up to its
    weights' hash, one set of tensor names -- since one config describes them
    all. A dense (``merged_full``) checkpoint is the whole decoder, which is
    exactly what this layout exists not to write.
    """
    _check_modeling_constants()
    paths, names = _named_checkpoints(release)
    pool_cache, output, card = _targets(release, pool_cache, output, card)

    first_metadata, _ = load_radar(paths[0])
    if first_metadata["decoder_state"] != "explicit_lora":
        raise ValueError("only adapter checkpoints export as trained tensors; a merged_full one is the whole decoder")
    identity = {key: value for key, value in first_metadata.items() if key not in PER_CHECKPOINT_KEYS}
    profile_fields = profile_fields_of(paths[0])
    pool = pool_for(first_metadata, pool_cache, profile_fields)
    tokenizer, llm_config = qwen_tokenizer_and_config(first_metadata)
    shared = {
        "radar_metadata": first_metadata,
        "llm_config": llm_config,
        "tokenizer": tokenizer,
        "pool": pool,
        "profile_fields": profile_fields,
    }
    probe_config = build_config(**shared, provenance={})
    trained_shapes = _trained_shapes(probe_config)

    _create(output)
    (output / CHECKPOINT_DIRECTORY).mkdir(exist_ok=True)
    recorded = {}
    for name, path in zip(names, paths):
        recorded[name] = _write_trained_tensors(
            path, name, output, identity=identity, trained_shapes=trained_shapes, first=paths[0],
            rank=probe_config.lora_rank,
        )

    config = build_config(**shared, provenance=_provenance(release, first_metadata, pool, {"checkpoints": recorded}))
    config.checkpoints = tuple(names)
    default = Path(release.checkpoint).parent.name
    config.default_checkpoint = default if default in names else names[-1]
    config.base_model = first_metadata["base_model_name_or_path"]
    config.base_model_revision = first_metadata["qwen_revision"]
    # No model is ever materialized, so the config carries the modeling file
    # and both auto classes itself.
    RadarConfig.register_for_auto_class()
    config.auto_map = {"AutoConfig": "modeling_radar.RadarConfig", "AutoModel": "modeling_radar.RadarModel"}
    _finish(output, config, tokenizer, card)
    print(f"exported {release.revision} to {output}: {len(names)} checkpoints over "
          f"{config.base_model}@{config.base_model_revision} ({describe_pool(pool)})")
    return output


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--revision", default=DEFAULT_REVISION, choices=sorted(RELEASES),
        help="the registered build to export (python -m src.radar.hub.releases lists them)",
    )
    parser.add_argument("--radar", help=f"PII-RADAR model.pth ({' or '.join(PROFILE_CONDITIONED)}); default: the revision's checkpoint")
    parser.add_argument("--pool-cache", help="10M pool cache root the model samples profiles from")
    parser.add_argument("--output", help="output directory; default: the revision's own")
    parser.add_argument("--card", help="model card to ship as README.md; default: the revision's own")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-verify", action="store_true", help="skip the parity check against the training code")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    release = resolve(args.revision)
    if release.checkpoints is not None:
        if args.radar:
            parser.error("--radar names one checkpoint; this revision ships every checkpoint its row names")
        output = export_checkpoints(release, pool_cache=args.pool_cache, output=args.output, card=args.card)
        if not args.no_verify:
            print(json.dumps(verify_checkpoints(output, device=args.device), indent=2))
        return 0
    radar_path = args.radar or release.checkpoint
    if not Path(radar_path).is_file():
        print(f"missing checkpoint: {radar_path}", file=sys.stderr)
        return 2
    output = export_radar(
        release, radar_path=radar_path, pool_cache=args.pool_cache, output=args.output, card=args.card
    )
    if not args.no_verify:
        print(json.dumps(verify_export(output, radar_path=radar_path, device=args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
