"""Fullgraph projection replay with the exact three D512 training schedules."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import paired
from .compare_situ_mx import capture, screen
from .direct_rotation import projection
from .direct_scale_probe import projection as baseline
from .tune_eden_projection import plan


@torch.no_grad()
def validate(graphs, x, w, dy, mask):
    for i in range(3):
        x.normal_()
        w.normal_(std=0.02)
        dy.normal_(std=0.01)
        if i == 1:
            x[::13] = 0
            w[::19] = 0
            dy[::7] = 0
        mask.random_(65536)
        state = torch.cuda.get_rng_state()
        for name in ("base", "rotate"):
            torch.cuda.set_rng_state(state)
            f, b, y, grads = graphs[name]
            f.replay()
            b.replay()
            if name == "base":
                saved = torch.cuda.get_rng_state()
                ref = grads
            else:
                if torch.equal(state, saved) or not torch.equal(
                    saved, torch.cuda.get_rng_state()
                ):
                    raise ValueError("RNG progression mismatch")
                torch.testing.assert_close(grads, ref, rtol=0, atol=0)
                torch.testing.assert_close(y, projection(x, w, mask), rtol=0, atol=0)


@torch.no_grad()
def noise(graph, mask, expected):
    # Hold inputs and weights fixed. Compare a single projection error to
    # the error in the output mean across independent sign patterns.
    total = torch.zeros_like(expected)
    rows = []
    for i in range(1, 65):
        mask.random_(65536)
        graph[0].replay()
        total.add_(graph[2])
        if i in (1, 4, 16, 64):
            avg = total / i
            rows.append(
                {
                    "patterns": i,
                    "relative_l2": float((avg - expected).norm() / expected.norm()),
                    "gain": float((avg * expected).sum() / expected.square().sum()),
                }
            )
    return rows


def run(n, reverse):
    torch.manual_seed(734)
    m, d = 4096, 512
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    mask = torch.randint(65536, (d // 16,), device="cuda", dtype=torch.int32)
    mx, cfg = plan("mx", 1, MXFP8Problem(m, n, d))
    ops = {
        "mx": mx,
        "base": partial(baseline, mode="base", reserve=False),
        "rotate": partial(projection, masks=mask),
    }
    graphs = {}
    for name in reversed(ops) if reverse else ops:
        torch.compiler.reset()
        graphs[name] = capture(ops[name], (x, w), dy)
    validate(graphs, x, w, dy, mask)
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    out = {"shape": [m, d, n], "mx_config": cfg, "screen": {}}
    for name, g in graphs.items():
        torch.manual_seed(815)
        _, scores = screen(g, ref)
        out["screen"][name] = scores
    out["noise"] = noise(graphs["rotate"], mask, ref[0])
    for ctrl in ("base", "mx") if reverse else ("mx", "base"):
        row = paired(graphs[ctrl], graphs["rotate"])
        # 'mx' and 'nv' are internal labels of the shared timing helper.
        row["ms"] = {ctrl: row["ms"]["mx"], "rotate": row["ms"]["nv"]}
        row["groups"] = [
            [[ctrl if name == "mx" else "rotate", *ms] for name, *ms in g]
            for g in row["groups"]
        ]
        out[ctrl] = row
        print(n, ctrl, row["speedup"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.path.exists():
        raise FileExistsError(args.path)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        data = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "reverse": args.reverse,
            "rows": [],
        }
        for n in (512, 1536) if args.reverse else (1536, 512):
            data["rows"].append(run(n, args.reverse))
            args.path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
