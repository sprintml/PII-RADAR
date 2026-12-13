"""Faker surrogates for the maskers, applied after the fact to their `[MASKED_*]` output.

`openpipe --openpipe-mode replace` (`openpipe_radar`) is the only scrubber that swaps PII for Faker
values in one pass. This package gives every *masker* the same treatment without re-running it: a
mask is a pure span substitution, so the values behind the tags are recoverable from the original
text, and `pii_redaction`'s own `FakePIIGenerator` then supplies the surrogate.
"""
