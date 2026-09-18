"""The row layout a template cache is written in, and the reader that loads it.

Rows share the natural cache's Arrow layout and reader
(:mod:`src.edit_regen.data.natural`) with the profile moved inside the
sequence: ``[target profile in Qwen tokens, EOS, document, EOS]``, labels
``-100`` over the profile, no encoder column. Only the text-conditioned ReGen
reads these rows correctly and it reads no other cache -- the model and this
reader both declare ``profile_prefix`` and the data bundle refuses a mismatch.
"""

from __future__ import annotations

import pyarrow as pa

from ..natural import (
    CachedNaturalProfileDataset,
    natural_arrow_schema,
    normalize_pii_positions,
)

# The one generation this package builds and the one it reads. Earlier
# generations -- the ModernBERT-column, single-persona, per-persona and
# subject-only caches, and every text-prefix cache built before the drawn date
# formats, the shortened states and the unpruned profile address -- are refused
# rather than listed here: they render different documents, and a run that
# silently trained on one would be comparing two corpora.
TEMPLATE_ALGORITHM = "template-profile-text-prefix-v5"
PRECOMPUTE_COMMAND = "bash bash_scripts/regen/precompute_template_profiles.bash"


def text_profile_arrow_schema() -> pa.Schema:
    """The natural row layout with the profile inside the sequence.

    ``labels`` is signed so ``-100`` can mark the profile, ``encoder_input_ids``
    is gone (the profile is in ``input_ids``) and ``profile_length`` records
    where the document starts. ``edit_spans`` and ``pii_positions`` stay in
    document coordinates: the model resolves them against the columns after the
    profile's EOS, and the gate evaluators measure their padding offset from
    the label masks, which exclude the profile.
    """
    fields = []
    for field in natural_arrow_schema():
        if field.name == "labels":
            fields.append(pa.field("labels", pa.list_(pa.int32())))
        elif field.name == "encoder_input_ids":
            fields.append(pa.field("profile_length", pa.uint32()))
        else:
            fields.append(field)
    return pa.schema(fields)


class CachedTextProfileTemplateDataset(CachedNaturalProfileDataset):
    """Placeholder templates rendered with 10M profiles, the profile in the row."""

    algorithm = TEMPLATE_ALGORITHM
    readable_algorithms = (TEMPLATE_ALGORITHM,)
    arrow_schema = staticmethod(text_profile_arrow_schema)
    profile_prefix = True

    def __init__(self, *args, precompute_command: str = PRECOMPUTE_COMMAND, **kwargs):
        self.precompute_command = precompute_command
        super().__init__(*args, **kwargs)

    def _fail(self, message):
        raise RuntimeError(
            f"Template profile cache at {self.cache_path}: {message}. "
            f"Build it with:\n  {self.precompute_command}"
        )

    def __getitem__(self, index):
        row = self._rows[self._index.resolve(index)]
        return {**row, "user_id": row["input_profile_id"],
                "label_user_id": row["label_profile_id"],
                "pii_positions": normalize_pii_positions(row["pii_positions"])}


__all__ = [
    "PRECOMPUTE_COMMAND",
    "TEMPLATE_ALGORITHM",
    "CachedTextProfileTemplateDataset",
    "text_profile_arrow_schema",
]
