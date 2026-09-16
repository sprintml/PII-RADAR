"""Regenerate one document with a ReGen model.

    python scripts/regen_demo.py
    python scripts/regen_demo.py --document "Call Ann Lee on +1 415 555 0134."
    python scripts/regen_demo.py --sample-profile --seed 7
    python scripts/regen_demo.py --model hub/ReGen-Text --sample-profile --required-field email

The weights are not on the Hub, so ``--model`` defaults to the local export
directory ``hub/ReGen`` written by ``python -m src.edit_regen.hub.export``; pass
``hub/ReGen-Text`` for the text-conditioned release, any other export directory,
or a Hub id once one carries weights.  The model brings its own modeling code
(``trust_remote_code=True``), so this script imports nothing from this
repository and needs only ``torch`` and ``transformers``.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModel

# The Hub repos (SprintML/ReGen, SprintML/ReGen-Text) carry the code and tokenizers only.
MODEL = "hub/ReGen"
DOCUMENT = (
    "Contact Ann Lee at ann.lee@example.org or +1 415 555 0134 before 03/12/1988."
)
# One "key:value; key:value" line; the fields the model knows are in
# model.config.profile_fields.
PROFILE = (
    "given_name:Mark; last_name:Twain; email:mark.twain@example.com; "
    "phone_number:+49 30 1234567; date_of_birth:1975-06-02"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=MODEL, help="local export directory (or a Hub repo id)")
    parser.add_argument("--document", default=DOCUMENT, help="document to regenerate")
    parser.add_argument("--profile", default=PROFILE, help="target profile, 'key:value; key:value'")
    parser.add_argument(
        "--sample-profile",
        action="store_true",
        help="draw the profile from the model's prior (the DDIM for ReGen, the 10M pool for "
        "ReGen-Text) instead of using --profile",
    )
    parser.add_argument(
        "--required-field",
        action="append",
        default=None,
        metavar="FIELD",
        help="ReGen-Text with --sample-profile: a field the sampled profile must state (repeatable)",
    )
    parser.add_argument(
        "--copy-thr",
        type=float,
        default=None,
        help="P(copy) below which a token is edited (default: the model's own)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for profile sampling")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.required_field and not args.sample_profile:
        parser.error("--required-field applies to --sample-profile only")

    model = AutoModel.from_pretrained(args.model, trust_remote_code=True)
    model = model.to(torch.device(args.device)).eval()

    generator = torch.Generator().manual_seed(args.seed)
    options = {"required_fields": args.required_field} if args.required_field else {}
    result = model.regenerate(
        [args.document],
        None if args.sample_profile else [args.profile],
        sample_profiles=args.sample_profile,
        copy_thr=args.copy_thr,
        generator=generator,
        **options,
    )

    if result.profile_texts is not None:
        profile = result.profile_texts[0]
    elif args.sample_profile:
        profile = "<sampled from the DDIM prior>"
    else:
        profile = args.profile
    print(f"source:  {args.document}")
    print(f"profile: {profile}")
    print(f"output:  {result.texts[0]}")
    # Each edit is the (source span, replacement) pair the gate and the CTC
    # decode produced; everything else is the source token, unchanged.
    for original, replacement in result.edits[0]:
        before = model.tokenizer.decode(original, skip_special_tokens=True)
        after = model.tokenizer.decode(replacement, skip_special_tokens=True)
        print(f"  edit: {before!r} -> {after!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
