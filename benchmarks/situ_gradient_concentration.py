"""Quartet II Appendix A style fixed-example estimator check for dense SiTU."""

import argparse
import json
from pathlib import Path

import torch

from rtx._nvfp4_mlp_reference import quant4, situ
from rtx.experimental_ms_eden_mlp import forward_config, ms_eden_mlp
from rtx.fp4_mlp import nvfp4_mlp


def ns(g):
    # Five-step FP32 Muon oracle. At zero previous momentum the first
    # Nesterov direction is a positive scalar multiple of the gradient.
    if g.size(0) > g.size(1):
        return ns(g.T).T
    q = g / g.norm().clamp_min(1e-7)
    for _ in range(5):
        s = q @ q.T
        q = 3.4445 * q + (-4.775 * s + 2.0315 * (s @ s)) @ q
    return q


def stats(t, r, source=None):
    delta = t - r
    out = {
        "nmse": float(delta.square().sum() / r.square().sum()),
        "projection_error": float((delta * r).sum() / r.square().sum()),
    }
    if source is not None:
        a, b = ns(t), ns(r)
        out["ns_cos"] = float(
            torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        )
        out["functional_nmse"] = float(
            (source @ (a - b).T).square().sum() / (source @ b.T).square().sum()
        )
    return out


def trial(seed, spiky):
    torch.manual_seed(seed)
    m, k, h = 2048, 768, 256

    def rand(*shape, std=1.0):
        return (torch.randn(*shape, device="cuda") * std).bfloat16()

    x, gu, down, dy = (
        rand(m, k),
        rand(h * 2, k, std=0.02),
        rand(k, h, std=0.02),
        rand(m, k, std=0.01),
    )
    if spiky:
        x[::32] *= 12
    cfg = forward_config(h, four_over_six=True)
    c = cfg.gate_up
    g, u = (
        quant4(x, c, c.x_scale_region_rows)
        @ quant4(gu, c, c.weight_scale_region_rows).T
    ).chunk(2, -1)
    product, dg, du = situ(g, u, cfg)
    dh = (dy.float() @ down.float()).bfloat16().float()
    dp = torch.cat((dh * dg, dh * du), dim=1).bfloat16().float()
    source = product.bfloat16().float()
    ref = [dp @ gu.float(), *(dp.T @ x.float()).chunk(2), dy.float().T @ source]
    args = [a.requires_grad_() for a in (x, gu, down)]

    def measure(grad):
        dx, dgu, dd = grad
        return {
            name: stats(t, r, s)
            for name, t, r, s in zip(
                ("dx", "gate", "up", "down"),
                (dx, *dgu.chunk(2), dd),
                ref,
                (None, x.detach().float(), x.detach().float(), source),
                strict=True,
            )
        }

    y = nvfp4_mlp(*args, config=cfg)
    base = measure([a.float() for a in torch.autograd.grad(y, args, dy)])
    fn = torch.compile(
        lambda x, g, w: ms_eden_mlp(x, g, w, config=cfg),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )
    for _ in range(3):
        torch.autograd.grad(fn(*args), args, dy)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        yy = fn(*args)
        grads = torch.autograd.grad(yy, args, dy)
    totals = [torch.zeros_like(v, dtype=torch.float32) for v in grads]
    data = {}
    for draw in range(1, 1025):
        graph.replay()
        if draw == 1:
            assert torch.equal(y, yy)
        for total, v in zip(totals, grads, strict=True):
            total.add_(v)
        if draw in (1, 4, 16, 64, 256, 1024):
            data[draw] = measure([a / draw for a in totals])
    return {
        "seed": seed,
        "spiky": spiky,
        "mxfp8": base,
        "ms_eden": data,
        "gate_above_4": float((g.abs() > 4).float().mean()),
        "up_above_25": float((u.abs() > 25).float().mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in (711, 712, 713):
            for spiky in (False, True):
                r = trial(seed, spiky)
                print(
                    seed,
                    spiky,
                    [round(d["gate"]["nmse"], 7) for d in r["ms_eden"].values()],
                    flush=True,
                )
                results.append(r)
                args.output.write_text(
                    json.dumps(results, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
