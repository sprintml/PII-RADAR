"""Two-rank behaviour of the replacement objective's collectives.

Rank-zero validation runs inside :func:`main_process_call`, so peers wait
there instead of entering the next backward pass, and a reporting failure
reaches every rank rather than stranding them at a later collective. A rank
whose microbatch has no editable span still has to reach the same backward.
"""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.edit_regen.runtime import main_process_call


def _init(rank, world_size, port):
    dist.init_process_group(
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}",
        rank=rank, world_size=world_size, timeout=timedelta(seconds=60),
    )


def _broadcast_worker(rank, port, queue):
    try:
        _init(rank, 2, port)
        calls = []
        result = main_process_call(lambda: calls.append(rank) or {"best_f1": 0.5})
        # Only rank zero ran the callback; both ranks hold its result.
        queue.put((rank, calls, result))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _failure_worker(rank, port, queue):
    try:
        _init(rank, 2, port)
        try:
            main_process_call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except RuntimeError as error:
            queue.put((rank, "raised", "boom" in str(error)))
        else:
            queue.put((rank, "no-raise", False))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _empty_span_worker(rank, port, queue):
    """Rank 1 has no editable span; both ranks must still reduce a gradient."""
    from tests.test_regen_objective import TinyConditionedModel, _tiny_batch

    try:
        _init(rank, 2, port)
        torch.manual_seed(3)
        model = TinyConditionedModel()
        batch = _tiny_batch()
        if rank == 1:
            batch["labels"] = torch.where(batch["attention_mask"].bool(), 10, -100)
            batch["edit_spans"] = [[], [], []]
        wrapped = torch.nn.parallel.DistributedDataParallel(model)
        outputs = wrapped(**batch)
        loss = outputs.copy_loss + outputs.edit_loss + outputs.token_loss
        loss.backward()
        gradients = {
            name: float(p.grad.abs().sum())
            for name, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        queue.put((rank, int(outputs.target_tokens), sorted(gradients)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(worker, port):
    context = mp.get_context("spawn")
    queue = context.Queue()
    handles = [
        context.Process(target=worker, args=(rank, port, queue)) for rank in (0, 1)
    ]
    for handle in handles:
        handle.start()
    results = [queue.get(timeout=180) for _ in handles]
    for handle in handles:
        handle.join(timeout=180)
        assert handle.exitcode == 0, f"rank exited {handle.exitcode}"
    return sorted(results)


def test_rank_zero_callback_result_reaches_every_rank():
    results = _run(_broadcast_worker, 29517)
    assert [row[1] for row in results] == [[0], []]
    assert all(row[2] == {"best_f1": 0.5} for row in results)


def test_rank_zero_callback_failure_reaches_every_rank():
    results = _run(_failure_worker, 29518)
    assert [row[1] for row in results] == ["raised", "raised"]
    assert all(row[2] for row in results)


def test_rank_without_editable_spans_still_reaches_the_backward():
    results = _run(_empty_span_worker, 29519)
    target_tokens = {rank: tokens for rank, tokens, _ in results}
    assert target_tokens == {0: 5, 1: 0}
    # DDP requires every rank to produce a gradient for every trained
    # parameter, including the rank whose replacement loss is a plain zero.
    for _, _, names in results:
        assert names == [
            "copy_gate.bias", "copy_gate.weight", "frame_expand.weight",
            "lora_A", "lora_B",
        ]
