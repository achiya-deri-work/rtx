"""Measure first calibration, cached dispatch and calibration of reordered packs."""

import argparse
import json
import time
from itertools import accumulate
from pathlib import Path

import torch

import rtx
from benchmarks.study_cute_panels import CASES
from rtx.autotune import tune_mxfp8_flash_attention


def run(path, name):
    torch.manual_seed(712)
    lengths = CASES[name]
    hk, d = (2, 128) if name == "short" else (8, 64)
    q, k, v = torch.randn(
        sum(lengths), 8 + 2 * hk, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    ).split((8, hk, hk), 1)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device=q.device, dtype=torch.int32)
    kw = {"cu_seqlens_q": cu, "max_seqlen_q": max(lengths), "causal": name != "images"}
    dy = torch.randn_like(q)

    def timing(fn):
        torch.cuda.synchronize()
        start = time.monotonic()
        v = fn()
        torch.cuda.synchronize()
        return v, time.monotonic() - start

    report = {"case": name, "torch": torch.__version__}
    for label, pack in [("first", lengths), ("reload", lengths), ("rotated", lengths[3:] + lengths[:3])]:
        plan, elapsed = timing(
            lambda pack=pack: tune_mxfp8_flash_attention(
                q,
                k,
                v,
                **kw,
                autotune_cache_dir=path.with_suffix(".cache"),
                workload_samples=[pack, pack, pack[::-1]],
            )
        )

        def step(plan=plan):
            y = rtx.mxfp8_flash_attention(q, k, v, **kw, plan=plan)
            return torch.autograd.grad(y, (q, k, v), dy)

        grads, step_s = timing(step)
        assert all(t.isfinite().all() for t in grads)
        report[label] = {"seconds": elapsed, "step_s": step_s, "plan": plan.schedule}
    print(report, flush=True)
    path.write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("name", choices=("images", "mixed", "short"))
    args = p.parse_args()
    run(args.path, args.name)
