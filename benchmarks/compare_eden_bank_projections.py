"""Check E36 training projections at the exact local token count."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import MXFP8Problem

from .compare_situ_mx import capture, measure, screen, speed
from .tune_eden_projection import plan

TRAIN = {"mx": 1, "nv": 0}


def schedule(arm, index, problem):
    if arm == "mx":
        return plan(arm, index, problem)
    cfg = {
        "k128": index != 3,
        "joint_dy": True,
        "packing": "fixed",
        "dw_tile": ("", "", "64x128", "64x128")[index],
        "join": index > 0,
        "fused_peaks": index > 0,
        "wide_store": index == 3,
    }
    return lambda x, w: eden_projection(x, w, **cfg), cfg


def timed(graphs, pick):
    group = measure({k: graphs[k][v] for k, v in pick.items()}, ("mx", "nv"), 12)
    ratios, gain = speed(group["groups"])
    print(pick, gain, flush=True)
    return {"pick": pick, "ratios": ratios, "speedup": gain, **group}


def verify(graphs):
    ref = None
    deviations = []
    for f, b, y, grads in graphs:
        torch.manual_seed(721)
        f.replay()
        b.replay()
        state = torch.cuda.get_rng_state()
        if ref is None:
            ref = (y, *grads)
            initial = state
        if not torch.equal(ref[0], y) or not torch.equal(initial, state):
            raise ValueError("Forward or random consumption changed")
        errors = [
            float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-20))
            for a, b in zip(ref[1:], grads, strict=True)
        ]
        if not all(e <= 0.005 for e in errors):
            raise ValueError(errors)
        deviations.append(errors)
    return deviations


def compare(n, reverse):
    m, d = 7680, 768
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    problem = MXFP8Problem(m, n, d)
    trials = {k: [] for k in TRAIN}
    graphs = {k: [] for k in TRAIN}
    order = []
    for i in range(4):
        for arm in ("nv", "mx") if bool(i % 2) != reverse else ("mx", "nv"):
            fn, cfg = schedule(arm, i, problem)
            start = perf_counter()
            g = capture(fn, (x, w), dy)
            torch.cuda.synchronize()
            graphs[arm].append(g)
            trials[arm].append(
                {"config": cfg, "capture_s": perf_counter() - start, "ms": []}
            )
            order.append((arm, i))
    errors = verify(graphs["nv"])
    for arm, i in order + order[::-1]:
        torch.manual_seed(631)
        ms, scores = screen(graphs[arm][i], ref)
        trials[arm][i]["ms"].append(ms)
        trials[arm][i]["cosine_rel_l2"] = scores
    chosen = {
        k: min(range(4), key=lambda i: sum(r[2] for r in trials[k][i]["ms"]))
        for k in TRAIN
    }
    pairs = {}
    for key in ("search", "train") if reverse else ("train", "search"):
        if pairs and chosen == TRAIN:
            pairs[key] = next(iter(pairs.values()))
        else:
            pairs[key] = timed(graphs, TRAIN if key == "train" else chosen)
    return {
        "shape": [m, d, n],
        "trials": trials,
        "nv_gradient_errors": errors,
        "same_pair": chosen == TRAIN,
        **pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a fresh path")
    data = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (768, 2304) if a.reverse else (2304, 768):
            torch.compiler.reset()
            data["rows"].append(compare(n, a.reverse))
            a.output.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
