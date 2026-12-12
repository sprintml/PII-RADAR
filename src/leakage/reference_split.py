"""The pairwise reference split of the leakage models (Tab. 15's four "training seeds").

Models ``2k`` and ``2k + 1`` train on complementary halves of one shuffle of the
sorted story users, seeded ``REFERENCE_SPLIT_SEED + k``: model ``2k`` takes the
first half, ``2k + 1`` the second. Every story is IN for one model of each pair and
OUT for the other, and model ``i`` is attacked with the models outside its pair as
references (with four models: one IN and one OUT reference per story).

The split is vendored from MOKA's ``MSpRInTReferenceMixin``
(``src/moka/dataset/P4Ms/base.py``), the reference choice from the source's
``scripts/eval_reference_pii_rmia_privasis.py``.
The training datasets, the extraction prompts and the reference pickles all take
the split from here, so they agree on every model's members.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

REFERENCE_SPLIT_SEED = 42


def reference_half(sorted_users: Sequence, reference_idx: int) -> list:
    """The users model ``reference_idx`` trains on; ``sorted_users`` must be sorted and of even length."""
    order = np.arange(len(sorted_users))
    np.random.RandomState(REFERENCE_SPLIT_SEED + reference_idx // 2).shuffle(order)
    shuffled = [sorted_users[idx] for idx in order]
    half = len(sorted_users) // 2
    return shuffled[:half] if reference_idx % 2 == 0 else shuffled[half:]


def validate_num_refs(num_refs: int) -> None:
    if num_refs < 4 or num_refs % 2:
        raise ValueError(f"--num-refs must be an even integer of at least 4; got {num_refs}.")


def reference_indices(ref_idx: int, num_refs: int) -> list[int]:
    """Every reference outside ``ref_idx``'s adjacent pair."""
    validate_num_refs(num_refs)
    if not 0 <= ref_idx < num_refs:
        raise IndexError(f"Reference index {ref_idx} is outside [0, {num_refs}).")
    pair_start = (ref_idx // 2) * 2
    return [i for i in range(num_refs) if i not in (pair_start, pair_start + 1)]
