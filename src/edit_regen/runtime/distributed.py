"""Collective helpers for rank-zero training callbacks and artifact writes."""

from __future__ import annotations

import traceback

import torch.distributed as dist


def main_process_call(callback, *, device=None):
    """Run a callable once and broadcast its result or failure to every rank.

    All training ranks must enter this call in the same order. In particular,
    peers wait during rank-zero validation instead of starting the next backward
    pass. Reporting failures propagate to peers instead of stranding them at a
    later collective. Single-process exceptions retain their original type.
    """
    if not dist.is_available() or not dist.is_initialized():
        return callback()
    payload = [None]
    if dist.get_rank() == 0:
        try:
            payload[0] = {"ok": True, "result": callback()}
        except Exception:
            payload[0] = {"ok": False, "error": traceback.format_exc()}
    dist.broadcast_object_list(payload, src=0, device=device)
    if not payload[0]["ok"]:
        raise RuntimeError(
            "Rank-zero training callback failed:\n" + payload[0]["error"]
        )
    return payload[0]["result"]


__all__ = ["main_process_call"]
