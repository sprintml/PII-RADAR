"""The row layout a template cache is written in, and the reader that loads it.

Rows share the natural cache's Arrow layout and reader
(:mod:`src.edit_regen.data.natural`) with the profile moved inside the
sequence: ``[target profile in Qwen tokens, EOS, document, EOS]``, labels
``-100`` over the profile. Only the text-conditioned ReGen
reads these rows correctly and it reads no other cache -- the model and this
reader both declare ``profile_prefix`` and the data bundle refuses a mismatch.
"""

from __future__ import annotations

import pyarrow as pa

from ..natural import (
    CachedNaturalProfileDataset,
    natural_arrow_schema,
    normalize_pii_positions,
    pii_spans_from_edits,
)

# What this package builds, and what it will still load.
#
# `v4` is the mixture before the postal surface forms were widened: numeric
# postcodes, states written short 40% of the time, countries always spelled
# out. Its row layout is this one exactly -- same schema, same prefix, same
# upsample factor -- so it is a corpus that differs only in what its documents
# say, which is the one kind of older generation worth keeping loadable: it is
# the before-picture any claim about the change is measured against. Nothing
# defaults to it. `config/tasks/template_profiles.yaml` names it under its own
# `_v6` tasks, and a run has to ask for them.
#
# Everything earlier stays refused rather than listed -- the encoder-column,
# single-persona, per-persona and subject-only caches, and the text-prefix
# caches built before the drawn date formats and the unpruned profile address.
# Those changed the row contract or the profile itself, so a run that silently
# trained on one would not be comparing two corpora but two experiments.
TEMPLATE_ALGORITHM = "template-profile-text-prefix-v5"
PREVIOUS_TEMPLATE_ALGORITHM = "template-profile-text-prefix-v4"
PRECOMPUTE_COMMAND = "bash bash_scripts/regen/precompute_template_profiles.bash"


def text_profile_arrow_schema() -> pa.Schema:
    """The natural row layout with the profile inside the sequence.

    ``labels`` is signed so ``-100`` can mark the profile, and ``profile_length``
    records where the document starts. ``edit_spans`` and ``pii_positions`` stay
    in document coordinates: the model resolves them against the columns after
    the profile's EOS, and the gate evaluators measure their padding offset from
    the label masks, which exclude the profile.

    The field order is the one every cache on disk was written in, so it is
    spelled out rather than derived: ``profile_length`` sits where the natural
    layout once carried its encoder column, after ``target_input_ids``.
    """
    natural = {field.name: field for field in natural_arrow_schema()}
    return pa.schema([
        natural["source_index"], natural["document_id"],
        natural["input_profile_id"], natural["label_profile_id"],
        natural["length"], natural["input_ids"],
        pa.field("labels", pa.list_(pa.int32())),
        natural["target_input_ids"],
        pa.field("profile_length", pa.uint32()),
        natural["pii_positions"], natural["edit_spans"], natural["char_spans"],
        natural["source_text"], natural["target_text"],
    ])


class CachedTextProfileTemplateDataset(CachedNaturalProfileDataset):
    """Placeholder templates rendered with 10M profiles, the profile in the row."""

    algorithm = TEMPLATE_ALGORITHM
    readable_algorithms = (TEMPLATE_ALGORITHM, PREVIOUS_TEMPLATE_ALGORITHM)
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
                "pii_positions": normalize_pii_positions(row["pii_positions"]),
                "pii_spans": pii_spans_from_edits(row["edit_spans"])}


__all__ = [
    "PRECOMPUTE_COMMAND",
    "PREVIOUS_TEMPLATE_ALGORITHM",
    "TEMPLATE_ALGORITHM",
    "CachedTextProfileTemplateDataset",
    "text_profile_arrow_schema",
]
