"""Parity of an exported ReGen with the training-time code, and of its profile pool draws.

``verify_export`` checks a one-checkpoint export, ``verify_checkpoints`` every
checkpoint of a trained-tensors export; both raise on the first mismatch and
otherwise return the report ``python -m src.edit_regen.hub.export`` prints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.edit_regen.data.cache_utils import sha256_file
from src.edit_regen.hub.modeling_regen import PROFILE_PREFIX_SEPARATOR, ReGenModel, _pad_rows
from src.edit_regen.hub.sources import load_metadata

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
# Copy thresholds the regenerated rows must agree at: the default first.
COPY_THRESHOLDS = (0.5, 0.25, 0.75)
TRAINABLE_COMPONENTS = {("full_decoder", "copy_gate", "frame_expand"), ("loras", "copy_gate", "frame_expand")}


# --------------------------------------------------------------------------
# The training-time reference
# --------------------------------------------------------------------------


def _reference_overrides(regen_metadata: dict[str, Any], upsample_factor: int, regen_path: str | Path) -> list[str]:
    """The evaluator overrides that rebuild the checkpoint's training model."""
    components = tuple(regen_metadata["trainable_components"])
    if components not in TRAINABLE_COMPONENTS:
        raise KeyError(components)
    overrides = [
        "preset=regen_new_better",
        f"model.trainable.components=[{','.join(components)}]",
        f"model.architecture.upsample_factor={int(upsample_factor)}",
        f"evaluation.target_ckpt_path={regen_path}",
    ]
    lora = regen_metadata.get("lora_topology")
    if lora and "loras" in components:
        # The checkpoint's own rank and alpha, pinned over the preset's rank-64
        # LoRA. A full-decoder checkpoint never reads `model.lora`.
        overrides += [
            f"model.lora.rank={int(lora['rank'])}",
            f"model.lora.alpha={float(lora['alpha'])}",
        ]
    return overrides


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


# --------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------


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


def _compare_gate(exported, reference, input_ids, attention_mask, document) -> dict[str, float]:
    """The copy probabilities over the document, which must agree to 1e-2."""
    probabilities = exported.copy_gate(exported._backbone(input_ids, attention_mask)).squeeze(-1).sigmoid().float()
    reference_hidden = reference.forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
    reference_probabilities = reference.copy_gate(reference_hidden).squeeze(-1).sigmoid().float()
    gate = {
        "gate_max_abs_diff": float((probabilities - reference_probabilities)[document].abs().max()),
        "gate_exact_match_rate": float((probabilities == reference_probabilities)[document].float().mean()),
    }
    if gate["gate_max_abs_diff"] > 1e-2:
        raise AssertionError(f"copy probabilities differ: {gate['gate_max_abs_diff']}")
    return gate


def _compare_regeneration(exported, reference, input_ids, attention_mask, document) -> None:
    """Token-exact rows and identical copy masks at every threshold, in document coordinates."""
    for copy_thr in COPY_THRESHOLDS:
        reference_rows, reference_edit = reference.generate(input_ids, attention_mask, copy_threshold=copy_thr)
        result = exported(input_ids, attention_mask, copy_thr=copy_thr)
        for row in range(input_ids.shape[0]):
            exported_row = result.output_ids[row][result.output_attention_mask[row].bool()].tolist()
            if exported_row != reference_rows[row]:
                raise AssertionError(f"regenerated tokens differ at copy_thr={copy_thr}, row {row}")
            exported_copy = result.copy_mask[row][result.attention_mask[row].bool()]
            if not torch.equal(exported_copy, ~reference_edit[row][document[row]]):
                raise AssertionError(f"copy masks differ at copy_thr={copy_thr}, row {row}")


def _regeneration_report(exported, result) -> dict[str, Any]:
    """Describe what the exported model did at its default threshold."""
    return {
        "edits_at_0.5": [len(edits) for edits in result.edits],
        "texts_at_0.5": exported.tokenizer.batch_decode(
            [ids[mask.bool()].tolist() for ids, mask in zip(result.output_ids, result.output_attention_mask)],
            skip_special_tokens=True,
        ),
    }


def verify_regen(exported: ReGenModel, regen_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Compare the document mask, gate probabilities and regenerated tokens with the training-time text ReGen."""
    overrides = _reference_overrides(load_metadata(regen_path), exported.config.upsample_factor, regen_path)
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
        report.update(_compare_gate(exported, reference, input_ids, attention_mask, document))
        _compare_regeneration(exported, reference, input_ids, attention_mask, document)
        report["regenerate_rows_checked"] = len(COPY_THRESHOLDS) * input_ids.shape[0]
        report.update(_regeneration_report(exported, exported(input_ids, attention_mask)))
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


# --------------------------------------------------------------------------
# The profile pool
# --------------------------------------------------------------------------


def _check_pool_draws(exported: ReGenModel) -> tuple[list[list[int]], list[str], list[list[int]]]:
    """Seeded draws that reproduce, each one EOS-closed profile, and draws constrained to required fields."""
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
    return rows, texts, constrained


def _check_given_profiles_lead(exported: ReGenModel, lines: int) -> None:
    """One given profile per document is the first line of its prefix; the rest come from the pool."""
    filled = exported.regenerate(
        list(VERIFY_DOCUMENTS), list(VERIFY_PROFILES), generator=torch.Generator().manual_seed(5)
    ).profile_texts
    for given, text in zip(VERIFY_PROFILES, filled):
        if text.split(PROFILE_PREFIX_SEPARATOR)[0] != given or text.count(PROFILE_PREFIX_SEPARATOR) != lines - 1:
            raise AssertionError(f"a given profile is not the first of {lines} lines: {text[:80]!r}")


def verify_profile_pool(exported: ReGenModel) -> dict[str, Any]:
    """Draw pool profiles through the exported model and regenerate under them."""
    rows, texts, constrained = _check_pool_draws(exported)
    result = exported.regenerate(list(VERIFY_DOCUMENTS), sample_profiles=True, generator=torch.Generator().manual_seed(3))
    lines = int(exported.config.prefix_profiles)
    if any(text.count(PROFILE_PREFIX_SEPARATOR) != lines - 1 for text in result.profile_texts):
        raise AssertionError(f"a sampled prefix does not hold {lines} profiles")
    if lines > 1:
        _check_given_profiles_lead(exported, lines)
    return {
        "pool_rows": len(exported.profile_pool),
        "pool_draws_checked": len(rows) + len(constrained),
        "pool_profile_texts": texts[:2],
        "sampled_mode_profiles": result.profile_texts,
        "sampled_mode_edits": [len(edits) for edits in result.edits],
        "sampled_mode_texts": result.texts,
    }


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------


def _load_exported(output: str | Path, device: torch.device) -> ReGenModel:
    return ReGenModel.from_pretrained(str(output)).to(device).eval()


def verify_export(output: str | Path, *, regen_path: str | Path, device: str = "cpu") -> dict[str, Any]:
    """Compare the exported ReGen with the training-time implementation; raise on mismatch."""
    device = torch.device(device)
    exported = _load_exported(output, device)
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
    exported = _load_exported(output, device)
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
