"""Spawn targets for test_tp.py.

Kept free of SGLang imports: a spawned child re-imports its target's module, and
importing SGLang activates the Spyre platform, which opens the single-tenant card.
"""

import os
import pickle
from types import SimpleNamespace

import torch

ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")


def report_env(q):
    q.put({k: os.environ.get(k) for k in ENV})


def collective_worker(rank, port, q):
    import torch.distributed as dist

    from sglang_spyre_backend import distributed as sd

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    coord = SimpleNamespace(world_size=2, device_group=dist.group.WORLD)
    out = {}
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3) + 10 * rank
    out["ar"] = sd.spyre_all_reduce(coord, x.clone())
    out["ar_compiled"] = torch.compile(lambda t: sd.spyre_all_reduce(coord, t), backend="eager")(x.clone())
    # 64-aligned shard: no padding; unaligned shard: CPU pad + strip.
    a = torch.full((2, 64), float(rank))
    out["ag"] = sd.spyre_all_gather(coord, a, dim=-1)
    u = torch.full((3, 5), float(rank + 1))
    out["ag_pad"] = sd.spyre_all_gather(coord, u, dim=-1)
    out["ag_compiled"] = torch.compile(lambda t: sd.spyre_all_gather(coord, t, -1), backend="eager")(a)
    # Dynamo falls back to running the frame eagerly when the guard raises at
    # trace time, so an unaligned compiled gather still returns the padded result;
    # the guard itself is checked directly.
    out["ag_pad_compiled"] = torch.compile(lambda t: sd.spyre_all_gather(coord, t, -1), backend="eager")(u)
    try:
        sd._all_gather_compiled(coord, u, 1)
        out["unaligned_compiled_raised"] = False
    except ValueError:
        out["unaligned_compiled_raised"] = True
    # By value: a queued tensor goes by fd, which the parent cannot fetch once this process exits.
    q.put((rank, pickle.dumps(out)))
    dist.destroy_process_group()
