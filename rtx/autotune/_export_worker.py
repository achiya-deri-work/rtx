"""Private CPU subprocess. Only the spawning parent holds the other socket."""

import os
from multiprocessing.connection import Connection


def serve(fd):
    import torch

    from ..kernels import _expert_cache as cache
    from ..runtime import load_kernel_symbol

    with Connection(fd) as channel:
        target = channel.recv()
        cache._export_device = target[4:8]
        if os.environ["CUDA_VISIBLE_DEVICES"] or cache._target() != target:
            raise RuntimeError("CuTe export environment mismatch")
        while True:
            try:
                job = channel.recv()
            except EOFError:
                return
            if job is None:
                return
            before = cache._stats.copy()
            error = None
            try:
                factory = load_kernel_symbol(job.module, job.symbol)
                factory(*job.args, **dict(job.kwargs))
            except Exception as exc:  # noqa: BLE001 - isolate compiler failure from GPU owner
                error = f"{type(exc).__name__}: {exc}"[:500]
            if torch.cuda.is_initialized():
                raise RuntimeError("unexpected CUDA context in compile worker")
            channel.send((dict(cache._stats - before), error))
