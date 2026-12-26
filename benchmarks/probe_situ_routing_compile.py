"""Can six private conditional routing graphs reuse just the compiled code?

Measure the compiler boundary in one benchmark process. Each
layer still owns its scores, assignments, CUDA graphs and conditional nodes.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import rtx
from rtx import _routing_hard as hard

from . import trained_moe_prefill as t
from .compare_trained_quota import configure


class Compiler:
    def __init__(self):
        self.calls = []
        self.original = hard._compile_body

    def __call__(self, fn, examples):
        start = perf_counter()
        result = self.original(fn, examples)
        self.calls.append([fn.__name__, perf_counter() - start])
        return result


def run(a):
    model, ids, origin = t.load(a)
    reference = json.loads(a.setup.read_text())
    if (
        origin["meta"] != reference["meta"]
        or reference["shard"] != a.shard
        or configure(model, True) != reference["router"]
        or t.prof.ev.cache_signature(a.cache) != reference["observations"]
    ):
        raise ValueError("Changed inference inputs")
    samples = []
    # Retain all snapshots so their routing owner IDs stay unique. The
    # first model primes compilation, loads kernels and warms the disk cache.
    copies = []
    seen = {}
    order = [False, False, True, True, False]
    if a.shard:
        order[1:] = [not flag for flag in order[1:]]
    with rtx.inference(policy=t.exp.POLICY, cache_dir=a.cache) as session:
        for i, reuse in enumerate(order):
            net = t.prepare(session, model, "nv", a.cache)
            copies.append(net)
            # Treat each snapshot as the first one for this code cache.
            hard._inference_stages.clear()
            key = hard._inference_key if reuse else lambda *_: None
            compiler = Compiler()
            with (
                patch.object(hard, "_inference_key", key),
                patch.object(hard, "_compile_body", compiler),
            ):
                for j, shape in enumerate(t.setup.SHAPES):
                    compiler.calls.clear()
                    x = t.setup.inputs(ids, shape)
                    y, first = t.exp.elapsed(lambda net=net, x=x: net(x))
                    z, warm = t.exp.elapsed(lambda net=net, x=x: net(x))
                    ref = reference["modes"]["separate"]["calls"][j]
                    if not y.equal(z) or t.exp.signature(y) != ref["hash"]:
                        raise ValueError("Changed readout")
                    for offset in (1, 2):
                        s = t.exp.signature(net(t.setup.inputs(ids, shape, offset)))
                        if s != seen.setdefault((j, offset), s):
                            raise ValueError("Changed dynamic routing")
                    calls = compiler.calls.copy()
                    if len(calls) != (3 if reuse else 18):
                        raise ValueError(("Unexpected compilation count", calls))
                    entry = {
                        "trial": i,
                        "reuse": reuse,
                        "tokens": shape[0] * shape[1],
                        "first_s": first,
                        "warm_s": warm,
                        "compile_s": sum(s for _, s in calls),
                        "calls": calls,
                    }
                    samples.append(entry)
                    print(i, reuse, shape, first, entry["compile_s"], flush=True)
    if t.prof.ev.cache_signature(a.cache) != reference["observations"]:
        raise ValueError("Tuning journal changed")
    with a.result.open("x") as f:
        json.dump(
            {"samples": samples, "meta": origin["meta"], "shard": a.shard},
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("setup", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    a.out = t.saved.OUT
    if a.result.exists():
        raise FileExistsError(a.result)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(a)
