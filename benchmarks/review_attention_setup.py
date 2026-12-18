"""Measure eager plan selection after warming default execution."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from itertools import accumulate

import torch

import rtx
from rtx.autotune.self_attention import _revision
from .review_varlen_attention import PACKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("images", "uniform", "mixed"), default="images")
    profile = parser.parse_args().profile
    torch.manual_seed(419)
    samples = None
    if profile == "mixed":
        from .qualify_attention_plans import HOLDOUT
        samples = list(HOLDOUT.values())
        lengths = HOLDOUT["shuffled"]
    else:
        lengths = PACKS["flat" if profile == "uniform" else "images"]
    x = torch.randn(sum(lengths), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angle = torch.randn(len(x), 32, device="cuda")
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    kwargs = dict(sin=angle.sin(), cos=angle.cos(), cu_seqlens=cu,
                  max_seqlen=1024 if profile == "uniform" else 2048)
    dy = torch.randn_like(x)
    base = rtx.MXFP8SelfAttention(512, device="cuda")

    def step():
        y = base(x, **kwargs)
        return torch.autograd.grad(y, (x, *base.parameters()), dy)

    def measure(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - start
        return dict(ms=dt*1000, peak_increment_bytes=torch.cuda.max_memory_allocated()-before)

    def layer(path):
        model = rtx.MXFP8SelfAttention(512, device="cuda", autotune="balanced", autotune_cache_dir=path)
        model.load_state_dict(base.state_dict())
        return model

    step()
    step()
    data = dict(profile=profile, ordinal=os.getenv("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), default_step=measure(step), trials=[])
    for _ in range(3):
        with tempfile.TemporaryDirectory() as path:
            model = layer(path)
            miss = measure(lambda: model.autotune_(x, **kwargs, workload_samples=samples))
            assert len(list(Path(path).rglob("*.json"))) == 1
            another = layer(path)
            disk = measure(lambda: another.autotune_(x, **kwargs))
            memory = measure(lambda: another.autotune_(x, **kwargs))
            assert model._plans == another._plans
            data["trials"].append(dict(miss=miss, cached=disk, local=memory,
                                       selected=next(iter(model._plans.values()))))
    print(json.dumps(dict(data, source=_revision()), indent=2))


if __name__ == "__main__":
    main()
