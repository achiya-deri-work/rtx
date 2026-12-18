"""Measure the best screened challenger against a calibrated fixed plan on held-out packs."""
import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
import tempfile
import time

import torch

import rtx
from .review_varlen_attention import PACKS
from rtx._qk_mxfp8_schedule import PLANS, candidates
from rtx.autotune.attention_plans import _capture, _errors, effort
from rtx.autotune.self_attention import _example, _measure, _revision
from rtx.autotune.mxfp8_attention import compare

HOLDOUT = {
    "shuffled": (1936, 256, 1600, 400, 1936, 1024, 784, 256) * 2,
    "tails": (513, 1025, 2047, 511) * 4,
    "sparse": (0, 2048, 0, 2048, 257, 1791, 1792, 256) * 2,
}
SHAPES = {"encoder": (8, 64, False), "decoder": (2, 128, True)}


def check(run, a, b):
    ga, ref = _capture(run, a, 3)
    gb, actual = _capture(run, b, 3)
    err = _errors(ref, actual, .005)
    if err is None:
        raise ValueError("invalid comparison")
    return dict(A=a, B=b, errors=err, **compare(ga, gb, repeats=4, gap=4))


def qualify(group, root, confirm=False):
    hk, d, causal = SHAPES[group]
    torch.manual_seed(419)
    model = rtx.MXFP8SelfAttention(8*d, num_kv_heads=hk, device="cuda", causal=causal,
                                   autotune="balanced", autotune_cache_dir=root)
    x = torch.randn(16384, 8*d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    pos = torch.randn(len(x), d//2, device=x.device)
    def cu(lengths):
        return torch.tensor(list(accumulate(lengths, initial=0)), device=x.device, dtype=torch.int32)
    kw = dict(sin=pos.sin(), cos=pos.cos(), cu_seqlens=cu(PACKS["images"]), max_seqlen=2048)
    packs = [PACKS[k] for k in ("images", "images", "flat", "skew")]
    torch.cuda.synchronize()
    start = time.monotonic()
    model.autotune_(x, **kw, workload_samples=packs)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    plan = next(iter(model._plans.values()))
    args = model._arguments(x, **kw)
    mask = tuple(t is not None and t.requires_grad for t in args[0])
    choices = candidates(len(x), 16, 2048, d, hk, causal, True, combined=True)
    report = dict(group=group, device=torch.cuda.get_device_name(), ordinal=os.getenv("CUDA_VISIBLE_DEVICES"),
                  torch=str(torch.__version__), source=_revision(), seed=419, cold_seconds=elapsed,
                  choices={i: PLANS[i].name for i in choices}, selected=plan,
                  calibration=json.loads(next(Path(root).rglob("*.json")).read_text()), holdout=[])
    fixtures = {k: PACKS[k] for k in ("images", "flat", "skew")} if confirm else HOLDOUT
    for name, lengths in fixtures.items():
        assert len(lengths) == 16 and sum(lengths) == len(x)
        profile = [lengths]
        _, trials = _measure(args, mask, profile, choices, effort(None, True))
        ratios = {0: 1., **{i: rows[0]["timing"]["paired_speedup"] for i, rows in trials.items()}}
        rival = max((i for i in ratios if i != plan), key=ratios.get)
        run = _example(args, mask, lengths)
        result = check(run, plan, rival)
        default = check(run, 0, plan) if plan and rival else None
        report["holdout"].append(dict(name=name, lengths=lengths, screen=ratios, comparison=result,
                                       default=default))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=SHAPES)
    parser.add_argument("--confirm", action="store_true", help="Repeat on the calibration packs")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root, torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(qualify(args.group, root, args.confirm), indent=2, allow_nan=False))
