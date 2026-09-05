"""Static proofs that a product-format search has no invalid competitor."""

from __future__ import annotations

from functools import lru_cache

from .search import Fragments, _Domains, _local_masks
from .semantics import email_marker_spans, semantic_valid


def semantic_redundant(field: str, target: str, fragments: Fragments) -> bool:
    """Return True only when every supplied product-domain choice is accepted.

    This shares the exact local acceptance masks used by semantic search. It
    only inspects static CPU metadata: scores and device tensors are unnecessary
    when the complement of the slot language is empty. False leaves the normal
    search responsible for its existing unsupported/no-invalid classification.

    Callers normally establish target validity first. Keeping that guard here
    also makes invalid targets and unsupported layouts conservative standalone
    inputs. Width-varying domains are left to the existing search unchanged.
    """
    if field not in {"cvv", "email", "mac_address"}:
        return False
    if semantic_valid(field, target) is not True:
        return False
    markers = email_marker_spans(target) if field == "email" else ()
    return _semantic_redundant_cached(field, len(target), _Domains(fragments), markers)


@lru_cache(maxsize=512)
def _semantic_redundant_cached(
    field: str,
    target_width: int,
    domains: _Domains,
    markers: tuple[tuple[int, int], ...],
) -> bool:
    fragments = domains.fragments
    if not fragments or any(not alternatives for alternatives in fragments):
        return False
    widths = tuple(len(alternatives[0]) for alternatives in fragments)
    if sum(widths) != target_width:
        return False
    if any(
        len(fragment) != width
        for alternatives, width in zip(fragments, widths, strict=True)
        for fragment in alternatives
    ):
        return False
    # A product language has no invalid path exactly when every option of every
    # nonempty slot passes its local predicate. Inspect the CPU tables directly;
    # do not materialize device masks or candidates merely to discover this.
    masks = _local_masks(field, fragments, markers).cpu
    return all(bool(mask.all()) for mask in masks)


__all__ = ["semantic_redundant"]
