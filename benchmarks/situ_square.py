"""Isolate 16x16 scale reuse on matched SiTU graphs. Unrotated RTN study only."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_ms_eden_mlp import forward_config
from rtx.fp4 import _outer_tensor_scale, _packed_fp4_view, compile_nvfp4_gemm
from rtx.fp4_mlp import nvfp4_mlp

from .compare_situ_backward import ORDERS, capture
from .situ_square_kernel import pack


def dual(x, square):
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 8
        or min(x.shape) <= 0
        or any(v % 128 for v in x.shape)
        or x.numel() >= 2**31
    ):
        raise ValueError("Expected aligned full BF16 tiles")
    m, k = x.shape
    outer = amax(x.detach())
    q, s, qt, st = [
        x.new_empty(size, dtype=dtype)
        for a, b in ((m, k), (k, m))
        for size, dtype in [
            ((a, b // 2), torch.uint8),
            ((a // 128, b // 128, 1024), torch.float8_e4m3fn),
        ]
    ]
    pack(x, outer, (q, s, qt, st), square)
    return (q, s, outer), (qt, st, outer)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def amax(x):
    return _outer_tensor_scale(x, "power2")


def gemm(a, b):
    q, s, f = a
    w, t, g = b
    m, k = q.shape[0], q.shape[1] * 2
    n = w.shape[0]
    if q.shape[1] != w.shape[1]:
        raise ValueError("Incompatible packed matrices")
    out = q.new_empty((m, n), dtype=torch.bfloat16)
    op = compile_nvfp4_gemm(
        NVFP4Problem(m, n, k),
        pingpong_config(fp4=True, tile_k=256 if k % 256 == 0 else 128),
        outer_factor_mode="pair",
    )
    op(_packed_fp4_view(q), _packed_fp4_view(w), s, t, out, torch.cat([f, g]))
    return out


def values(p):
    g, u = p.float().chunk(2, dim=1)
    return (g / 4).tanh(), g.sigmoid(), (u / 25).tanh()


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def product(p):
    t, s, v = values(p)
    return ((4 * t * s) * (25 * v)).bfloat16()


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def adjoint(p, dh):
    t, s, v = values(p)
    dg = dh.float() * 25 * v * s * (1 - t * t + 4 * t * (1 - s))
    du = dh.float() * 4 * t * s * (1 - v * v)
    return torch.cat([dg, du], dim=1).bfloat16()


class Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, policy):
        a, at = dual(x, "X" in policy)
        b, bt = dual(gu, "W" in policy)
        pre = gemm(a, b)
        z, zt = dual(product(pre), "X" in policy)
        w, wt = dual(down, "W" in policy)
        ctx.square = "G" in policy
        ctx.save_for_backward(pre, *at, *bt, *zt, *wt)
        return gemm(z, w)

    @staticmethod
    def backward(ctx, dy):
        pre, *packed = ctx.saved_tensors
        at, bt, zt, wt = [packed[i : i + 3] for i in range(0, 12, 3)]
        g, gt = dual(dy.contiguous(), ctx.square)
        dh = gemm(g, wt)
        dd = gemm(gt, zt)
        p, pt = dual(adjoint(pre, dh), ctx.square)
        return gemm(p, bt), gemm(pt, at), dd, None


def record(args, dy, policy):
    def f():
        return Direct.apply(*args, policy)

    for _ in range(3):
        torch.autograd.grad(f(), args, dy)
    fw, bw = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fw, stream=torch.cuda.current_stream()):
        y = f()
    with torch.cuda.graph(bw, stream=torch.cuda.current_stream()):
        grads = torch.autograd.grad(y, args, dy)
    return fw, bw, y, grads


@torch.no_grad()
def errors(arm, ref):
    def err(t, r):
        return float((t.float() - r.float()).norm() / r.float().norm())

    return [err(x, y) for x, y in zip((arm[2], *arm[3]), ref, strict=True)]


def bench(m, k, h):
    torch.manual_seed(612)
    torch._dynamo.reset_code(amax.__wrapped__.__code__)

    def rand(a, b, std):
        return (torch.randn(a, b, device="cuda") * std).bfloat16()

    args = [
        t.requires_grad_()
        for t in (rand(m, k, 1), rand(h * 2, k, 0.02), rand(k, h, 0.02))
    ]
    dy = rand(m, k, 0.01)
    arms = {p: record(args, dy, p) for p in ("independent", "W", "WX", "WXG")}
    cfg = forward_config(h)
    arms["mx"] = capture(lambda *a: nvfp4_mlp(*a, config=cfg), args, dy)
    checks = []
    for stress in (False, True):
        if stress:
            with torch.no_grad():
                args[0][::32].mul_(12)
                dy.normal_(std=0.01)
        x, gu, w = [t.float() for t in args]
        t, s, v = values(x @ gu.T)
        y = (4 * t * s * 25 * v) @ w.T
        ref = y, *torch.autograd.grad(y, (x, gu, w), dy.float())
        for f, b, _, _ in arms.values():
            f.replay()
            b.replay()
        checks.append({n: errors(arm, ref) for n, arm in arms.items()})
        assert torch.equal(arms["WX"][2], arms["WXG"][2])
    with torch.no_grad():
        args[0].normal_()
    groups = []
    for i, order in enumerate(("AB" * 3, *ORDERS)):
        if i > 1:
            time.sleep(4)
        rows = {n: [] for n in arms if n != "independent"}
        names = list(rows)
        for name in names[i % len(names) :] + names[: i % len(names)]:
            for label in order:
                f, b, _, _ = arms["independent" if label == "A" else name]
                a, z, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                a.record()
                f.replay()
                z.record()
                b.replay()
                c.record()
                c.synchronize()
                rows[name].append(
                    [label, a.elapsed_time(z), z.elapsed_time(c), a.elapsed_time(c)]
                )
        if i:
            groups.append(rows)
    summary = {}
    for name in groups[0]:
        paired = [
            [
                [median(r[j] for r in g[name] if r[0] == a) for j in (1, 2, 3)]
                for a in "AB"
            ]
            for g in groups
        ]
        ratios = [
            [x / y for x, y in zip(base, arm, strict=True)] for base, arm in paired
        ]
        summary[name] = {
            "speedup": [median(t) for t in zip(*ratios, strict=True)],
            "joint_range": [min(r[-1] for r in ratios), max(r[-1] for r in ratios)],
            "ms": [median(g[1][j] for g in paired) for j in range(3)],
            "baseline_ms": [median(g[0][j] for g in paired) for j in range(3)],
        }
    print(m, k, h, summary, flush=True)
    return {"shape": [m, k, h], "checks": checks, "summary": summary, "groups": groups}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in ((2048, 768, 256), (8192, 768, 1536), (8192, 1024, 2560)):
            report["cases"].append(bench(*shape))
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
