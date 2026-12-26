"""Isolate Torch RNG lowering on the three 4K projections with backward misses."""

import argparse
import json
from pathlib import Path

import torch

from rtx.fp8 import MXFP8Problem

from .compare_situ_mx import capture, measure, screen, speed
from .profile_eden_projection import trace
from .score_nvfp4_goal import score
from .tune_eden_projection import plan

# Configs from the four-way screens in projexpanded.json.
# Keep the previous winners fixed across both compiler settings.
CASES = ((512, 2), (1536, 1), (768, 3))


def aten_capture(fn, args, dy):
    """Apply fallback_random on the compiled function only."""
    fn = torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "fallback_random": True},
    )
    for _ in range(3):
        torch.autograd.grad(fn(*args), args, dy)
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(f, stream=stream):
        y = fn(*args)
    with torch.cuda.graph(b, stream=stream):
        grads = torch.autograd.grad(y, args, dy)
    return f, b, y, grads


def check_controls(fn, graphs, x, w, dy):
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            dy.normal_(std=0.01)
        start = torch.cuda.get_rng_state()
        y = fn(x, w)
        grads = torch.autograd.grad(y, (x, w), dy)
        end = torch.cuda.get_rng_state()
        for arm in ("default", "aten"):
            f, b, got, grad = graphs[arm]
            torch.cuda.set_rng_state(start)
            f.replay()
            b.replay()
            torch.testing.assert_close(got, y, atol=0, rtol=0)
            state = torch.cuda.get_rng_state()
            if torch.equal(state, start):
                raise ValueError("No random numbers consumed")
            if arm == "aten":
                if not torch.equal(state, end):
                    raise ValueError("Eager generator state differs")
                for a, r in zip(grad, grads, strict=True):
                    torch.testing.assert_close(a, r, atol=0, rtol=0)
            saved = [v.clone() for v in grad]
            f.replay()
            b.replay()
            unchanged = [a.equal(r) for a, r in zip(grad, saved, strict=True)]
            if torch.equal(state, torch.cuda.get_rng_state()) or any(unchanged):
                raise ValueError(f"Frozen draw {arm} {seed} {unchanged}")
            torch.cuda.set_rng_state(start)
            f.replay()
            b.replay()
            for a, r in zip(grad, saved, strict=True):
                torch.testing.assert_close(a, r, atol=0, rtol=0)


def compare(n, idx, profile=False):
    m, d = 4096, 512
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    problem = MXFP8Problem(m, n, d)
    nv, cfg = plan("nv", idx, problem, peaks=True)
    mx, mxcfg = plan("mx", 1, problem, peaks=True)
    graphs = {}
    checks = {}
    for arm in ("default", "aten", "mx"):
        g = (aten_capture if arm == "aten" else capture)(
            mx if arm == "mx" else nv, (x, w), dy
        )
        graphs[arm] = g
        checks[arm] = screen(g, ref)[1]
    check_controls(nv, graphs, x, w, dy)
    pair = measure(graphs, ("default", "aten"), 12)
    renamed = [
        [("mx" if key == "default" else "nv", *ms) for key, *ms in group]
        for group in pair["groups"]
    ]
    pair["ratios"], pair["speedup"] = speed(renamed)
    result = measure({"mx": graphs["mx"], "nv": graphs["aten"]}, ("mx", "nv"), 12)
    ratios, sp = speed(result["groups"])
    row = {
        "shape": (m, d, n),
        "nv": cfg,
        "mx": mxcfg,
        "within_nv": pair,
        "checks": checks,
        "seeds": [711, 712, 713],
        "ratios": ratios,
        "speedup": sp,
        **result,
    }
    row["scorecard"] = list(score("projrng", row))
    print((m, d, n), pair["speedup"], sp, flush=True)
    if profile:
        row["nodes"] = {arm: trace(graphs[arm]) for arm in ("default", "aten")}
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    doc = {
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in CASES:
            torch.compiler.reset()
            doc["rows"].append(compare(*case, a.profile))
            a.output.write_text(json.dumps(doc, allow_nan=False) + "\n")
