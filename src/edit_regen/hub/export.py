"""Export a trained ReGen run into the standalone Hub layout.

    python -m src.edit_regen.hub.export --device cuda:0
    python -m src.edit_regen.hub.export --revision lora_rank64 --device cuda:0
    python -m src.edit_regen.hub.export --regen outputs/regen/<run>/model.pth --output outputs/hub/ReGen-staging

The exporter re-serializes the training envelope (``model.pth``) into one
``model.safetensors`` next to ``config.json``, ``modeling_regen.py``, the model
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
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.data.cache_utils import tokenizer_fingerprint
from src.edit_regen.data.contracts import DEFAULT_MIXTURE, MIXTURES, TEN_M_PROFILE_KEYS
from src.edit_regen.data.profiles.serialization import PROFILE_PREFIX_SEPARATOR as TRAINED_PREFIX_SEPARATOR
from src.edit_regen.hub.modeling_regen import (
    ATTENTION_MODES,
    CHECKPOINT_DIRECTORY,
    PROFILE_FIELDS,
    PROFILE_PREFIX_SEPARATOR,
    REPLACEMENT_OBJECTIVES,
    ReGenConfig,
    ReGenModel,
    _pad_rows,
)
from src.edit_regen.hub.releases import DEFAULT_REVISION, RELEASES, Release, resolve

POOL_SUBSETS = ("profiles", "mockaroo_profiles")
POOL_SPLITS = ("train", "validation")
POOL_SERIALIZATION = "plain-key-value-v2"

# The checkpoint envelopes an export reads, and whether each reads a profile:
# ReGen's own, and the unconditioned ablation, whose rows are the document alone.
PROFILE_CONDITIONED = {"text_profile_conditioned_regen": True, "non_conditioned_regen": False}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_envelope(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "metadata" not in payload or "state_dict" not in payload:
        raise ValueError(f"{path} is not a {{metadata, state_dict}} checkpoint envelope")
    return dict(payload["metadata"]), dict(payload["state_dict"])


def load_metadata(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise ValueError(f"{path} is not a {{metadata, state_dict}} checkpoint envelope")
    return dict(payload["metadata"])


def _check_modeling_constants() -> None:
    """The standalone modeling file restates what training renders; refuse it once the two drift apart."""
    if tuple(TEN_M_PROFILE_KEYS) != tuple(PROFILE_FIELDS):
        raise ValueError("modeling_regen.PROFILE_FIELDS drifted from TEN_M_PROFILE_KEYS")
    if PROFILE_PREFIX_SEPARATOR != TRAINED_PREFIX_SEPARATOR:
        raise ValueError("modeling_regen.PROFILE_PREFIX_SEPARATOR drifted from the one training joins profiles with")


def _expect(metadata: dict[str, Any], **expected: Any) -> None:
    """Each key must equal its value, or be one of them when the value is a tuple."""
    bad = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if (metadata.get(key) not in value if isinstance(value, tuple) else metadata.get(key) != value)
    }
    if bad:
        raise ValueError(f"checkpoint metadata mismatch (found, expected): {bad}")


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------


def load_regen(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return the ReGen metadata and state dict after structural checks.

    The envelope records how the checkpoint attends, the objective its frames
    were trained under and whether it reads a profile; the exported model
    implements each variant ``modeling_regen`` names, and refuses the rest here.
    """
    metadata, state = load_envelope(path)
    _expect(
        metadata,
        checkpoint_type=tuple(PROFILE_CONDITIONED),
        format_version=1,
        qwen_attention_mode=ATTENTION_MODES,
        objective=REPLACEMENT_OBJECTIVES,
        decoder_state=("merged_full", "explicit_lora"),
    )
    if PROFILE_CONDITIONED[metadata["checkpoint_type"]]:
        _expect(metadata, input_layout="text-profile-prefix-v1")
        if metadata.get("profile_separator_id") is None or metadata["profile_separator_id"] == metadata.get("slot_token_id"):
            raise ValueError("the checkpoint does not record a profile separator distinct from PAD")
    if int(metadata["upsample_factor"]) < 1 or metadata.get("slot_token_id") is None:
        raise ValueError("the checkpoint does not record a usable CTC frame factor and blank")
    return metadata, state


def qwen_tokenizer_and_config(metadata: dict[str, Any]) -> tuple[Any, Qwen3Config]:
    """The decoder's tokenizer (left padding, as in training) and its bf16 config."""
    repo, revision = metadata["base_model_name_or_path"], metadata["qwen_revision"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    llm_config = Qwen3Config.from_pretrained(repo, revision=revision)
    llm_config.dtype = torch.bfloat16
    return tokenizer, llm_config


def stock_qwen_state(metadata: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The frozen Qwen3 weights a LoRA checkpoint sits on, without the tied ``lm_head``."""
    qwen = Qwen3ForCausalLM.from_pretrained(
        metadata["base_model_name_or_path"], revision=metadata["qwen_revision"], dtype=torch.bfloat16
    )
    state = {}
    for name, value in qwen.state_dict().items():
        if name == "lm_head.weight":  # tied to model.embed_tokens.weight
            continue
        if not name.startswith("model."):
            raise ValueError(f"unexpected Qwen3 key {name}")
        state[name] = value.detach().clone()
    del qwen
    return state


# --------------------------------------------------------------------------
# Pool cache
# --------------------------------------------------------------------------


def same_tokenizer(first: tuple[str, str], second: tuple[str, str]) -> bool:
    """Whether two ``(repository, revision)`` tokenizers tokenize alike.

    Qwen3-4B ships Qwen3-0.6B's tokenizer byte for byte, so a pool tokenized
    for one is the other's too. Both are loaded and fingerprinted here, the
    one way the caches fingerprint a tokenizer, rather than trusting
    fingerprints recorded under other library versions; a tokenizer that
    cannot be loaded is not shown to be the same.
    """
    try:
        tokenizers = [AutoTokenizer.from_pretrained(repository, revision=revision) for repository, revision in (first, second)]
    except (OSError, ValueError):
        return False
    return tokenizer_fingerprint(tokenizers[0]) == tokenizer_fingerprint(tokenizers[1])


def profile_fields_of(checkpoint: str | Path) -> tuple[str, ...]:
    """The fields a checkpoint's run reads, in render order: its mixture's schema, v7's for a run before mixtures."""
    from src.edit_regen.config import run_config_path

    source = run_config_path(checkpoint)
    data = {} if source is None else OmegaConf.to_container(OmegaConf.load(source)).get("data") or {}
    return tuple(MIXTURES[data.get("mixture", DEFAULT_MIXTURE)].schema.keys)


def inspect_pool(
    pool_cache: str | Path, *, profile_fields: tuple[str, ...], qwen_repository: str, qwen_revision: str
) -> dict[str, Any]:
    """Check the pool cache ReGen will sample from and describe it for the config.

    The pool's ``input_ids`` are the profile prefixes verbatim, so the cache
    must have been rendered with the model's grammar, with a field vocabulary
    that opens the model's -- a mixture may append fields to the 10M pool's,
    whose profiles are then valid prefixes that state none of them -- and
    tokenized by the model's own tokenizer revision; ``ProfilePool`` then reads
    ``<path>/<subset>/<split>.arrow`` by convention, which the manifests confirm.
    """
    root = Path(pool_cache).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    pooled_fields = tuple(manifest["profile_keys"])
    if profile_fields[: len(pooled_fields)] != pooled_fields:
        raise ValueError(f"{root} renders a field vocabulary that does not open the model's {profile_fields}")
    if manifest.get("profile_serialization") != POOL_SERIALIZATION:
        raise ValueError(f"{root} uses profile serialization {manifest.get('profile_serialization')!r}, not {POOL_SERIALIZATION!r}")
    pooled = (manifest.get("qwen_repository"), manifest.get("qwen_revision"))
    if pooled != (qwen_repository, qwen_revision) and not same_tokenizer(pooled, (qwen_repository, qwen_revision)):
        raise ValueError(
            f"{root} was tokenized by {pooled[0]}@{pooled[1]}, whose tokenizer is not the one of "
            f"the checkpoint's decoder {qwen_repository}@{qwen_revision}"
        )
    rows: dict[str, dict[str, int]] = {}
    for subset in POOL_SUBSETS:
        subset_manifest = json.loads((root / subset / "manifest.json").read_text())
        if tuple(subset_manifest["profile_keys"]) != pooled_fields:
            raise ValueError(f"{subset} cache uses a different field vocabulary")
        rows[subset] = {}
        for split in POOL_SPLITS:
            entry = subset_manifest["splits"][split]
            if entry["filename"] != f"{split}.arrow":
                raise ValueError(f"{subset}/{split} is stored as {entry['filename']!r}; ProfilePool expects {split}.arrow")
            if not (root / subset / entry["filename"]).is_file():
                raise FileNotFoundError(root / subset / entry["filename"])
            rows[subset][split] = int(entry["record_count"])
    return {
        "path": str(root),
        "algorithm": manifest["algorithm"],
        "profile_schema": manifest.get("profile_schema"),
        "profile_keys": list(pooled_fields),
        "profile_serialization": manifest["profile_serialization"],
        "qwen": {"repository": pooled[0], "revision": pooled[1]},
        "subsets": list(POOL_SUBSETS),
        "splits": list(POOL_SPLITS),
        "rows": rows,
        "total_rows": sum(sum(per_split.values()) for per_split in rows.values()),
    }


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def pool_for(
    regen_metadata: dict[str, Any], pool_cache: str | Path, profile_fields: tuple[str, ...]
) -> dict[str, Any] | None:
    """The checked pool a conditioned checkpoint samples profiles from; an unconditioned one reads none."""
    if not PROFILE_CONDITIONED[regen_metadata["checkpoint_type"]]:
        return None
    return inspect_pool(
        pool_cache,
        profile_fields=profile_fields,
        qwen_repository=regen_metadata["base_model_name_or_path"],
        qwen_revision=regen_metadata["qwen_revision"],
    )


def describe_pool(pool: dict[str, Any] | None) -> str:
    return "no profile pool: unconditioned" if pool is None else f"profile pool: {pool['path']}, {pool['total_rows']} rows"


def build_config(
    *,
    regen_metadata: dict[str, Any],
    llm_config: Qwen3Config,
    pad_token_id: int,
    eos_token_id: int,
    pool: dict[str, Any] | None,
    profile_fields: tuple[str, ...],
    provenance: dict[str, Any],
) -> ReGenConfig:
    conditioned = PROFILE_CONDITIONED[regen_metadata["checkpoint_type"]]
    if int(regen_metadata["slot_token_id"]) != pad_token_id:
        raise ValueError("the CTC blank is expected to be PAD")
    if conditioned and int(regen_metadata["profile_separator_id"]) != eos_token_id:
        raise ValueError("the profile separator is expected to be EOS, which regenerate() closes profiles with")
    dense = regen_metadata["decoder_state"] == "merged_full"
    lora = regen_metadata.get("lora_topology") or {}
    if not dense and list(lora.get("targets", ())) != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError(f"unexpected LoRA targets {lora.get('targets')}")
    return ReGenConfig(
        llm_config=llm_config,
        lora_rank=0 if dense else int(lora["rank"]),
        lora_alpha=0.0 if dense else float(lora["alpha"]),
        lora_targets=() if dense else tuple(lora["targets"]),
        attention_mode=str(regen_metadata["qwen_attention_mode"]),
        replacement_objective=str(regen_metadata["objective"]),
        upsample_factor=int(regen_metadata["upsample_factor"]),
        slot_token_id=int(regen_metadata["slot_token_id"]),
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        profile_conditioned=conditioned,
        # An unconditioned row has no profile to close: EOS stands in, unread.
        profile_separator_id=int(regen_metadata["profile_separator_id"]) if conditioned else eos_token_id,
        copy_thr=0.5,
        profile_fields=profile_fields,
        # Absent from every checkpoint trained on one profile per prefix.
        prefix_profiles=int(regen_metadata.get("prefix_profiles", 1)),
        profile_pool_path=None if pool is None else pool["path"],
        profile_pool_subsets=POOL_SUBSETS,
        profile_pool_splits=POOL_SPLITS,
        source_checkpoints=provenance,
        dtype="bfloat16",
        attn_implementation="sdpa",
    )


def assemble_state_dict(
    regen_metadata: dict[str, Any], regen_state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The dense decoder plus heads of a ``merged_full`` checkpoint, or stock Qwen3 plus adapters and heads."""
    regen_state = dict(regen_state)
    if regen_metadata["decoder_state"] == "merged_full":
        head = regen_state.pop("lm_head.weight", None)
        if head is None or not torch.equal(head, regen_state["model.embed_tokens.weight"]):
            raise ValueError("lm_head is untied from embed_tokens; the hub model decodes with the tied embedding")
        return regen_state
    assembled = stock_qwen_state(regen_metadata)
    for name, value in regen_state.items():
        if name in assembled:
            raise ValueError(f"ReGen checkpoint overrides a frozen Qwen3 tensor: {name}")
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


def write_export(model, output: Path, tokenizer, card: Path) -> None:
    """Write config, weights, modeling file, model card and tokenizer into ``output``."""
    # `outputs/hub/ReGen-<revision>` is a symlink onto the shared disk on this cluster, and a
    # newly registered revision has the link before the directory behind it. `mkdir`
    # refuses a dangling symlink however `exist_ok` is set, so create what it points at.
    output.resolve().mkdir(parents=True, exist_ok=True)
    type(model.config).register_for_auto_class()
    type(model).register_for_auto_class("AutoModel")
    model.save_pretrained(output, safe_serialization=True, max_shard_size="20GB")
    model.config.dtype = torch.bfloat16
    model.config.save_pretrained(output)
    tokenizer.save_pretrained(output)
    shutil.copyfile(card, output / "README.md")
    widen_to_directory(output)


def export_regen(
    release: Release,
    *,
    regen_path: str | Path | None = None,
    pool_cache: str | Path | None = None,
    output: str | Path | None = None,
    card: str | Path | None = None,
) -> Path:
    """Write the standalone ReGen directory for ``release`` and return its path.

    Every argument defaults to the revision's own row; an explicit one replaces
    it, which is how a run that is not registered yet gets staged. The exported
    config points at the pool cache by absolute path: the model samples its
    profile prefixes from that cache's Qwen renderings.
    """
    _check_modeling_constants()
    regen_path = release.checkpoint if regen_path is None else regen_path
    pool_cache = release.pool if pool_cache is None else pool_cache
    card = release.card_path if card is None else Path(card)
    output = Path(release.directory if output is None else output)
    regen_metadata, regen_state = load_regen(regen_path)
    profile_fields = profile_fields_of(regen_path)
    pool = pool_for(regen_metadata, pool_cache, profile_fields)
    tokenizer, llm_config = qwen_tokenizer_and_config(regen_metadata)
    provenance = {
        "revision": release.revision,
        "revision_description": release.description,
        "regen_checkpoint": str(Path(regen_path).resolve()),
        "regen_sha256": sha256_file(regen_path),
        "regen_objective": regen_metadata["objective"],
        "regen_decoder_state": regen_metadata["decoder_state"],
        "regen_trainable_components": list(regen_metadata.get("trainable_components") or ()),
        # Adapters a dense checkpoint was merged from before full fine-tuning, if any.
        "regen_lora_topology": regen_metadata.get("lora_topology"),
        "qwen": {"repository": regen_metadata["base_model_name_or_path"], "revision": regen_metadata["qwen_revision"]},
        "profile_pool": pool,
    }
    config = build_config(
        regen_metadata=regen_metadata,
        llm_config=llm_config,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        pool=pool,
        profile_fields=profile_fields,
        provenance=provenance,
    )
    model = ReGenModel(config).to(torch.bfloat16)
    for name, parameter in model.model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            parameter.data = parameter.data.float()
    _load_assembled(model, assemble_state_dict(regen_metadata, regen_state))
    write_export(model, output, tokenizer, card)
    print(f"exported {release.revision} to {output} ({describe_pool(pool)})")
    return output


# Envelope keys that may differ between checkpoints of one run.
PER_CHECKPOINT_KEYS = ("state_dict_sha256",)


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
    paths = release.checkpoint_paths
    if not paths:
        raise FileNotFoundError(f"no checkpoint matches {release.checkpoints!r} under {release.checkpoint.parent.parent}")
    names = [path.parent.name for path in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"checkpoint names collide: {names}")
    pool_cache = release.pool if pool_cache is None else pool_cache
    card = release.card_path if card is None else Path(card)
    output = Path(release.directory if output is None else output)

    first_metadata, _ = load_regen(paths[0])
    if first_metadata["decoder_state"] != "explicit_lora":
        raise ValueError("only adapter checkpoints export as trained tensors; a merged_full one is the whole decoder")
    identity = {key: value for key, value in first_metadata.items() if key not in PER_CHECKPOINT_KEYS}
    profile_fields = profile_fields_of(paths[0])
    pool = pool_for(first_metadata, pool_cache, profile_fields)
    tokenizer, llm_config = qwen_tokenizer_and_config(first_metadata)
    # The tensors a model built from this config trains, in the dtypes the full
    # export stores them in: adapters in float32, everything else in bfloat16.
    probe_config = build_config(
        regen_metadata=first_metadata, llm_config=llm_config, pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id), pool=pool,
        profile_fields=profile_fields, provenance={},
    )
    with torch.device("meta"):
        probe = ReGenModel(probe_config)
    trained_shapes = {
        name: tuple(parameter.shape)
        for name, parameter in probe.named_parameters()
        if name.endswith(("lora_A", "lora_B")) or not name.startswith("model.")
    }
    del probe

    output.resolve().mkdir(parents=True, exist_ok=True)
    (output / CHECKPOINT_DIRECTORY).mkdir(exist_ok=True)
    recorded = {}
    for name, path in zip(names, paths):
        metadata, state = load_regen(path)
        drift = {
            key: (metadata.get(key), identity.get(key))
            for key in set(metadata) | set(identity)
            if key not in PER_CHECKPOINT_KEYS and metadata.get(key) != identity.get(key)
        }
        if drift:
            raise ValueError(f"{path} is not the same model as {paths[0]} (found, expected): {drift}")
        if {key: tuple(value.shape) for key, value in state.items()} != trained_shapes:
            raise ValueError(f"{path} does not hold exactly the trained tensors of a {probe_config.lora_rank}-rank ReGen")
        tensors = {
            key: value.to(torch.float32 if key.endswith(("lora_A", "lora_B")) else torch.bfloat16).contiguous()
            for key, value in state.items()
        }
        digest = sha256_file(path)
        save_file(
            tensors,
            str(output / CHECKPOINT_DIRECTORY / f"{name}.safetensors"),
            metadata={"checkpoint": name, "source": str(path.resolve()), "source_sha256": digest},
        )
        recorded[name] = {"regen_checkpoint": str(path.resolve()), "regen_sha256": digest}
        print(f"  {name}: {len(tensors)} trained tensors from {path}", flush=True)

    provenance = {
        "revision": release.revision,
        "revision_description": release.description,
        "checkpoints": recorded,
        "regen_objective": first_metadata["objective"],
        "regen_decoder_state": first_metadata["decoder_state"],
        "regen_trainable_components": list(first_metadata.get("trainable_components") or ()),
        "regen_lora_topology": first_metadata.get("lora_topology"),
        "qwen": {"repository": first_metadata["base_model_name_or_path"], "revision": first_metadata["qwen_revision"]},
        "profile_pool": pool,
    }
    config = build_config(
        regen_metadata=first_metadata, llm_config=llm_config, pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id), pool=pool, profile_fields=profile_fields, provenance=provenance,
    )
    config.checkpoints = tuple(names)
    default = Path(release.checkpoint).parent.name
    config.default_checkpoint = default if default in names else names[-1]
    config.base_model = first_metadata["base_model_name_or_path"]
    config.base_model_revision = first_metadata["qwen_revision"]
    # No model is ever materialized, so the config carries the modeling file
    # and both auto classes itself.
    ReGenConfig.register_for_auto_class()
    config.auto_map = {"AutoConfig": "modeling_regen.ReGenConfig", "AutoModel": "modeling_regen.ReGenModel"}
    config.save_pretrained(output)
    tokenizer.save_pretrained(output)
    shutil.copyfile(card, output / "README.md")
    widen_to_directory(output)
    print(f"exported {release.revision} to {output}: {len(names)} checkpoints over "
          f"{config.base_model}@{config.base_model_revision} ({describe_pool(pool)})")
    return output


# --------------------------------------------------------------------------
# Verification against the training-time code
# --------------------------------------------------------------------------

VERIFY_DOCUMENTS = (
    "Contact Ann Lee at ann.lee@example.org or +1 415 555 0134 before 03/12/1988.",
    "John Smith (born 1975-06-02) lives at 12 Baker Street, London, NW1 6XE. Card 4111 1111 1111 1111.",
    "Patient Maria Garcia, DOB 12.04.1990, phone 0049 30 1234567, IP 192.168.4.22, passport X1234567.",
    "Nothing personal here: the meeting is on Monday and the weather forecast says rain.",
)
VERIFY_PROFILES = (
    "given_name:Ann; last_name:Lee; email:ann.lee@example.org; phone_number:+1 415 555 0134",
    "given_name:Mark; last_name:Twain; date_of_birth:1975-06-02; city:Berlin; credit_card_number:5500 0000 0000 0004",
    "given_name:Li; last_name:Wei; ip_address:10.0.0.7; passport:K9876543; phone_number:+86 10 8888 8888",
    "region:eu; sex:female; given_name:Eva; last_name:Novak; country:Czechia",
)


def _cpu_overrides(device: torch.device) -> list[str]:
    return ["trainer.bf16=false", "+trainer.use_cpu=true"] if device.type == "cpu" else []


def _load_reference(overrides: list[str], regen_path: str | Path, device: torch.device):
    from src.edit_regen.config import (
        args_from_config,
        compose_config,
        with_run_model_config,
    )
    from src.edit_regen.evaluation.regen.detection import load_evaluation_model

    config = compose_config("evaluate", overrides)
    config = with_run_model_config(config, overrides=overrides)
    model_args, _, training_args = args_from_config(config)
    reference, _, _ = load_evaluation_model(
        config, model_args=model_args, training_args=training_args, target_ckpt_path=str(regen_path), seed=42
    )
    return reference.to(device).eval()


def _regeneration_report(exported, result) -> dict[str, Any]:
    """Describe what the exported model did at its default threshold."""
    return {
        "edits_at_0.5": [len(edits) for edits in result.edits],
        "texts_at_0.5": exported.tokenizer.batch_decode(
            [ids[mask.bool()].tolist() for ids, mask in zip(result.output_ids, result.output_attention_mask)],
            skip_special_tokens=True,
        ),
    }


def _compare_regeneration(exported, reference, input_ids, attention_mask, document, run_exported, run_reference) -> None:
    """Token-exact rows and identical copy masks at three thresholds, in document coordinates."""
    for copy_thr in (0.5, 0.25, 0.75):
        reference_rows, reference_edit = run_reference(copy_thr)
        result = run_exported(copy_thr)
        for row in range(input_ids.shape[0]):
            exported_row = result.output_ids[row][result.output_attention_mask[row].bool()].tolist()
            if exported_row != reference_rows[row]:
                raise AssertionError(f"regenerated tokens differ at copy_thr={copy_thr}, row {row}")
            exported_copy = result.copy_mask[row][result.attention_mask[row].bool()]
            if not torch.equal(exported_copy, ~reference_edit[row][document[row]]):
                raise AssertionError(f"copy masks differ at copy_thr={copy_thr}, row {row}")


def _compare_gate(probabilities: torch.Tensor, reference_probabilities: torch.Tensor, document: torch.Tensor, report: dict) -> None:
    report["gate_max_abs_diff"] = float((probabilities - reference_probabilities)[document].abs().max())
    report["gate_exact_match_rate"] = float((probabilities == reference_probabilities)[document].float().mean())
    if report["gate_max_abs_diff"] > 1e-2:
        raise AssertionError(f"copy probabilities differ: {report['gate_max_abs_diff']}")


def _verify_batch(exported: ReGenModel, device: torch.device):
    """``[profile, EOS, document, EOS]`` rows (the document alone, unconditioned), left-padded: the contract the model builds itself.

    A several-profile prefix is every verification profile in turn from the
    row's own, so the parity check never reaches for the pool.
    """
    documents = exported._tokenize_documents(list(VERIFY_DOCUMENTS))
    if exported.config.profile_conditioned:
        lines = int(exported.config.prefix_profiles)
        prefixes = exported.tokenize_profiles([
            [VERIFY_PROFILES[(row + line) % len(VERIFY_PROFILES)] for line in range(lines)]
            for row in range(len(documents))
        ])
    else:
        prefixes = [[] for _ in documents]
    rows = [[*prefix, *document] for prefix, document in zip(prefixes, documents)]
    return _pad_rows(rows, exported.config.pad_token_id, device, left=True)


def verify_regen(exported: ReGenModel, regen_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Compare the document mask, gate probabilities and regenerated tokens with the training-time text ReGen."""
    regen_metadata = load_metadata(regen_path)
    trainable_group = {
        ("full_decoder", "copy_gate", "frame_expand"): "full_decoder_heads",
        ("loras", "copy_gate", "frame_expand"): "loras_heads",
    }[tuple(regen_metadata["trainable_components"])]
    overrides = [
        "preset=regen/regen_new_better",
        f"model/trainable={trainable_group}",
        f"model.architecture.upsample_factor={int(exported.config.upsample_factor)}",
        f"evaluation.target_ckpt_path={regen_path}",
    ]
    lora = regen_metadata.get("lora_topology")
    if lora and trainable_group == "loras_heads":
        # The preset's rank-64 group is swapped for `none`, which carries the
        # keys; the checkpoint's own rank and alpha are then pinned over them,
        # which is what restores a rank no group file names. A full-decoder
        # checkpoint keeps the preset's group, which it never reads.
        overrides += [
            "model/lora=none",
            f"model.lora.rank={int(lora['rank'])}",
            f"model.lora.alpha={float(lora['alpha'])}",
        ]
    reference = _load_reference(overrides + _cpu_overrides(device), regen_path, device)
    input_ids, attention_mask = _verify_batch(exported, device)
    report: dict[str, Any] = {
        "objective": str(exported.config.replacement_objective),
        "upsample_factor": int(exported.config.upsample_factor),
        "verified_against_training_code": True,
    }
    with torch.no_grad():
        document = exported.document_mask(input_ids, attention_mask)
        if not torch.equal(document, reference.scored_mask(input_ids, attention_mask)):
            raise AssertionError("document masks differ")
        hidden = exported._backbone(input_ids, attention_mask)
        probabilities = exported.copy_gate(hidden).squeeze(-1).sigmoid().float()
        reference_hidden = reference.forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
        reference_probabilities = reference.copy_gate(reference_hidden).squeeze(-1).sigmoid().float()
        _compare_gate(probabilities, reference_probabilities, document, report)
        _compare_regeneration(
            exported,
            reference,
            input_ids,
            attention_mask,
            document,
            lambda thr: exported(input_ids, attention_mask, copy_thr=thr),
            lambda thr: reference.generate(input_ids, attention_mask, copy_threshold=thr),
        )
        report["regenerate_rows_checked"] = 3 * input_ids.shape[0]
        report.update(_regeneration_report(exported, exported(input_ids, attention_mask)))
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def verify_profile_pool(exported: ReGenModel) -> dict[str, Any]:
    """Draw pool profiles through the exported model and regenerate under them."""
    eos = int(exported.config.profile_separator_id)
    rows = exported.sample_profile_ids(8, generator=torch.Generator().manual_seed(7))
    again = exported.sample_profile_ids(8, generator=torch.Generator().manual_seed(7))
    if rows != again:
        raise AssertionError("pool draws are not reproducible under a seeded generator")
    texts = exported.tokenizer.batch_decode([row[:-1] for row in rows], skip_special_tokens=True)
    for row, text in zip(rows, texts):
        if row[-1] != eos or eos in row[:-1]:
            raise AssertionError("a pool profile is not closed by exactly one EOS")
        if not text.startswith(f"{exported.config.profile_fields[0]}:"):
            raise AssertionError(f"a pool profile does not start with the first field: {text[:40]!r}")
    required = ["national_id", "passport"]
    constrained = exported.sample_profile_ids(4, required_fields=required, generator=torch.Generator().manual_seed(11))
    for text in exported.tokenizer.batch_decode([row[:-1] for row in constrained], skip_special_tokens=True):
        if any(f"{name}:" not in text for name in required):
            raise AssertionError(f"a required field is missing from a constrained draw: {text[:60]!r}")
    result = exported.regenerate(list(VERIFY_DOCUMENTS), sample_profiles=True, generator=torch.Generator().manual_seed(3))
    lines = int(exported.config.prefix_profiles)
    if any(text.count(PROFILE_PREFIX_SEPARATOR) != lines - 1 for text in result.profile_texts):
        raise AssertionError(f"a sampled prefix does not hold {lines} profiles")
    if lines > 1:
        # One given profile per document: it is the first line, the rest come from the pool.
        filled = exported.regenerate(
            list(VERIFY_DOCUMENTS), list(VERIFY_PROFILES), generator=torch.Generator().manual_seed(5)
        ).profile_texts
        for given, text in zip(VERIFY_PROFILES, filled):
            if text.split(PROFILE_PREFIX_SEPARATOR)[0] != given or text.count(PROFILE_PREFIX_SEPARATOR) != lines - 1:
                raise AssertionError(f"a given profile is not the first of {lines} lines: {text[:80]!r}")
    return {
        "pool_rows": len(exported.profile_pool),
        "pool_draws_checked": len(rows) + len(constrained),
        "pool_profile_texts": texts[:2],
        "sampled_mode_profiles": result.profile_texts,
        "sampled_mode_edits": [len(edits) for edits in result.edits],
        "sampled_mode_texts": result.texts,
    }


def verify_export(output: str | Path, *, regen_path: str | Path, device: str = "cpu") -> dict[str, Any]:
    """Compare the exported ReGen with the training-time implementation; raise on mismatch."""
    device = torch.device(device)
    exported = ReGenModel.from_pretrained(str(output)).to(device).eval()
    report = verify_regen(exported, regen_path, device)
    if exported.config.profile_conditioned:
        report.update(verify_profile_pool(exported))
    return report


def verify_checkpoints(output: str | Path, *, device: str = "cpu") -> dict[str, Any]:
    """Verify every checkpoint of a trained-tensors export against its own training envelope.

    One model is loaded; each checkpoint is swapped in with ``load_checkpoint``,
    which is the path users take, and compared with the training code restoring
    the ``model.pth`` that checkpoint was exported from.
    """
    device = torch.device(device)
    exported = ReGenModel.from_pretrained(str(output)).to(device).eval()
    sources = exported.config.source_checkpoints["checkpoints"]
    report: dict[str, Any] = {"checkpoints": {}}
    for name in exported.config.checkpoints:
        exported.load_checkpoint(name)
        source = sources[name]["regen_checkpoint"]
        if sha256_file(source) != sources[name]["regen_sha256"]:
            raise AssertionError(f"{source} changed since {name} was exported")
        result = verify_regen(exported, source, device)
        report["checkpoints"][name] = {
            key: result[key] for key in ("gate_max_abs_diff", "gate_exact_match_rate", "regenerate_rows_checked")
        } | {"edits_at_0.5": result["edits_at_0.5"]}
        print(f"  {name}: {json.dumps(report['checkpoints'][name])}", flush=True)
    exported.load_checkpoint(exported.config.default_checkpoint)
    if exported.config.profile_conditioned:
        report.update(verify_profile_pool(exported))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--revision", default=DEFAULT_REVISION, choices=sorted(RELEASES),
        help="the registered build to export (python -m src.edit_regen.hub.releases lists them)",
    )
    parser.add_argument("--regen", help=f"ReGen model.pth ({' or '.join(PROFILE_CONDITIONED)}); default: the revision's checkpoint")
    parser.add_argument("--pool-cache", help="10M pool cache root the model samples profiles from")
    parser.add_argument("--output", help="output directory; default: the revision's own")
    parser.add_argument("--card", help="model card to ship as README.md; default: the revision's own")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-verify", action="store_true", help="skip the parity check against the training code")
    args = parser.parse_args(argv)
    release = resolve(args.revision)
    if release.checkpoints is not None:
        if args.regen:
            parser.error("--regen names one checkpoint; this revision ships every checkpoint its row names")
        output = export_checkpoints(release, pool_cache=args.pool_cache, output=args.output, card=args.card)
        if not args.no_verify:
            print(json.dumps(verify_checkpoints(output, device=args.device), indent=2))
        return 0
    regen_path = args.regen or release.checkpoint
    if not Path(regen_path).is_file():
        print(f"missing checkpoint: {regen_path}", file=sys.stderr)
        return 2
    output = export_regen(
        release, regen_path=regen_path, pool_cache=args.pool_cache, output=args.output, card=args.card
    )
    if not args.no_verify:
        print(json.dumps(verify_export(output, regen_path=regen_path, device=args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
