"""Regenerate one document with a ReGen model.

    python -m src.edit_regen.hub.demo
    python -m src.edit_regen.hub.demo --revision lora_rank64
    python -m src.edit_regen.hub.demo --revision regen_ckpts --checkpoint checkpoint-7029
    python -m src.edit_regen.hub.demo --document "Call Ann Lee on +1 415 555 0134."
    python -m src.edit_regen.hub.demo --sample-profile --seed 7
    python -m src.edit_regen.hub.demo --sample-profile --required-field email
    python -m src.edit_regen.hub.demo --revision abl_unconditioned   # reads no profile at all

The weights are not on the Hub, so ``--model`` defaults to the local export
directory ``outputs/hub/ReGen`` written by ``python -m src.edit_regen.hub.export``;
pass any other export directory, or a Hub id once one carries weights.
``--revision <name>`` names a build of ``src/edit_regen/hub/releases.py``
instead and loads the directory that revision exports to, which is how the
dense release and an alternative are run against the same document.  An export
of several checkpoints (``config.checkpoints``) loads its last one unless
``--checkpoint <name>`` picks another.  The model
brings its own modeling code (``trust_remote_code=True``), so apart from the
stdlib-only registry in :mod:`src.edit_regen.hub.releases` this imports nothing
from this repository and needs only ``torch`` and ``transformers``.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModel

from src.edit_regen.hub.releases import resolve

# The Hub repo (SprintML/ReGen) carries the code and tokenizers only.
MODEL = "outputs/hub/ReGen"
DOCUMENT = (
    "Contact Ann Lee at ann.lee@example.org or +1 415 555 0134 before 03/12/1988."
)
# One "key:value; key:value" line; the fields the model knows are in
# model.config.profile_fields.
PROFILE = (
    "given_name:Mark; last_name:Twain; email:mark.twain@example.com; "
    "phone_number:+49 30 1234567; date_of_birth:1975-06-02"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=MODEL, help="local export directory (or a Hub repo id)")
    parser.add_argument(
        "--revision",
        help="load the directory this registered build exports to, instead of --model "
        "(`python -m src.edit_regen.hub.releases` lists them)",
    )
    parser.add_argument(
        "--checkpoint",
        help="for an export of several checkpoints: which one to load (default: the last)",
    )
    parser.add_argument("--document", default=DOCUMENT, help="document to regenerate")
    parser.add_argument("--profile", help="target profile, 'key:value; key:value' (default: a fixed example)")
    parser.add_argument(
        "--sample-profile",
        action="store_true",
        help="draw the profile from the 10M pool instead of using --profile",
    )
    parser.add_argument(
        "--required-field",
        action="append",
        default=None,
        metavar="FIELD",
        help="with --sample-profile: a field the sampled profile must state (repeatable)",
    )
    parser.add_argument(
        "--copy-thr",
        type=float,
        default=None,
        help="P(copy) below which a token is edited (default: the model's own)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for profile sampling")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def _print_result(model, path: str, revision: str | None, document: str, result, conditioned: bool) -> None:
    profile = result.profile_texts[0] if conditioned else "(none: the model reads the document alone)"
    print(
        f"model:   {path}"
        + (f" (revision {revision})" if revision else "")
        + (f" [{model.checkpoint}]" if model.checkpoint else "")
    )
    print(f"source:  {document}")
    print(f"profile: {profile}")
    print(f"output:  {result.texts[0]}")
    # Each edit is the (source span, replacement) pair the gate and the CTC
    # decode produced; everything else is the source token, unchanged.
    for original, replacement in result.edits[0]:
        before = model.tokenizer.decode(original, skip_special_tokens=True)
        after = model.tokenizer.decode(replacement, skip_special_tokens=True)
        print(f"  edit: {before!r} -> {after!r}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.required_field and not args.sample_profile:
        parser.error("--required-field applies to --sample-profile only")
    if args.revision is not None and args.model != MODEL:
        parser.error("--revision and --model both name what to load; pass one")

    path = args.model
    if args.revision is not None:
        # The registry is what knows where a build was exported to.
        try:
            path = str(resolve(args.revision).directory)
        except KeyError as error:
            parser.error(error.args[0])

    options = {} if args.checkpoint is None else {"checkpoint": args.checkpoint}
    model = AutoModel.from_pretrained(path, trust_remote_code=True, **options)
    model = model.to(torch.device(args.device)).eval()
    # Which build this directory holds, as the exporter recorded it.
    revision = (model.config.source_checkpoints or {}).get("revision")
    # Older exports predate the unconditioned ablation and are all conditioned.
    conditioned = getattr(model.config, "profile_conditioned", True)
    if not conditioned and (args.profile is not None or args.sample_profile):
        parser.error(f"{path} is unconditioned: it reads the document alone and takes no profile")

    generator = torch.Generator().manual_seed(args.seed)
    options = {"required_fields": args.required_field} if args.required_field else {}
    result = model.regenerate(
        [args.document],
        None if args.sample_profile or not conditioned else [args.profile or PROFILE],
        sample_profiles=args.sample_profile,
        copy_thr=args.copy_thr,
        generator=generator,
        **options,
    )
    _print_result(model, path, revision, args.document, result, conditioned)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
