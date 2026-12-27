"""Screen full backward schedules with joint QKV destinations, then retest on fresh inputs."""

import json
import sys
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import _mxfp8_cute as mx
from rtx._mxfp8_cute_batch import _backward, _forward
from rtx.kernels import mx_attention_cute as kernel

from .train_packed_batch import tables


def measure(g):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    events[0].record()
    for _ in range(4):
        g.replay()
    events[1].record()
    events[1].synchronize()
    return events[0].elapsed_time(events[1]) / 4


def run(out):
    torch.manual_seed(441)
    n = 25600
    x = torch.randn(n, 48, 64, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(n, 16, 64, device="cuda", dtype=torch.bfloat16)
    cu, s, c = tables(n)
    w = torch.ones(2, 1, 64, device="cuda")
    gain = torch.randn(16, 1, 1, device="cuda") * 0.2
    args = [w, gain, s, c]
    seed = mx.Plan(2, 9, 2, 29, 1)
    results = []

    def capture(p):
        params = dy, cu, saved, args, 512, list(p)
        _backward(*params)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = _backward(*params)
        g.replay()
        return g, y

    def compare(p, orders):
        g, y = capture(p)
        e = []
        for l, r in zip(y, ref, strict=True):
            assert l.isfinite().all()
            e.append(
                float(
                    torch.linalg.norm(l.float() - r.float()) / torch.linalg.norm(r.float()).clamp(min=1e-7)
                )
            )
        if max(e) > 0.005:
            print("reject", p, e, flush=True)
            return
        samples = []
        for order in orders:
            a, b = [], []
            for code in order:
                (a if code == "A" else b).append(measure(base if code == "A" else g))
            samples.append({"a": a, "b": b, "speedup": median(a) / median(b)})
        speedup = median(s["speedup"] for s in samples)
        results.append(
            {"plan": p, "description": mx.describe(p), "errors": e, "samples": samples, "speedup": speedup}
        )
        print(p.backward, p.inverse, round(speedup, 4), round(max(e), 6), flush=True)
        out.write_text(json.dumps(results))

    # Interleave published plans with compiler, reload, raster and stats choices.
    extra = [
        mx.Bwd(8, 2, mask, compiler, raster, prefetch_stats=True, stage_stats=stage)
        for mask, compiler, raster, stage in (
            (1, 2, 0, False),
            (1, 3, 0, False),
            (1, 6, 0, False),
            (6, 0, 0, True),
            (6, 0, 1, True),
            (1, 0, 0, True),
            (6, 1, 2, True),
            (6, 2, 2, True),
            (6, 6, 0, True),
            (7, 0, 2, True),
            (3, 0, 2, True),
            (6, 0, 2, False),
            (5, 0, 2, False),
            (1, 1, 1, False),
            (1, 0, 1, False),
        )
    ]
    with (
        patch.object(mx, "BWD", mx.BWD[:40] + tuple(extra)),
        patch.object(kernel, "COMPILERS", kernel.COMPILERS + (kernel.Compiler(registers=128),)),
        patch.object(mx, "COMPILERS", kernel.COMPILERS),
    ):
        saved = _forward(x, cu, args, 512, 1e-5, list(seed))
        base, ref = capture(seed)
        for _ in range(12):
            base.replay()
        small = ["ABBA", "BAAB"]
        for b in [
            29,
            31,
            33,
            40,
            34,
            41,
            12,
            42,
            8,
            43,
            17,
            44,
            11,
            45,
            18,
            46,
            38,
            47,
            25,
            48,
            49,
            50,
            51,
            52,
            53,
            54,
        ]:
            compare(seed._replace(backward=b), small)
        best = max(results, key=lambda r: r["speedup"])["plan"]
        for inv in (2, 3, 4, 5):
            compare(best._replace(inverse=inv), small)
        finalists = [r["plan"] for r in sorted(results, key=lambda r: -r["speedup"])[:4]]
        del base, ref, saved
        x.normal_()
        dy.normal_()
        saved = _forward(x, cu, args, 512, 1e-5, list(seed))
        base, ref = capture(seed)
        for plan in finalists:
            compare(plan, ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"])


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
