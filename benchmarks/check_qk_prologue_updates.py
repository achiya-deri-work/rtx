"""Compare prologue gradients and AdamW updates on a seeded synthetic attention task."""

import argparse

import torch
from torch.nn import functional as F

from rtx import qknorm_rope_scale


def reference(q, k, weight, log_scale, s, c):
    def rotate(x, w):
        n = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        a, b = (n * w).chunk(2, -1)
        return torch.cat((a * c - b * s, b * c + a * s), -1)
    return rotate(q, weight[0]) * log_scale.exp(), rotate(k, weight[1])


def measure(dim, args):
    torch.manual_seed(args.seed)
    dev = args.device
    shape = (args.batch, args.heads, args.tokens, dim)
    base = (torch.ones(2, 1, dim, device=dev),
            torch.zeros(args.heads, 1, 1, device=dev))
    modes = ("fp32", "dense", "mxfp8")
    weights = {mode: tuple(p.clone().requires_grad_() for p in base) for mode in modes}
    optim = {mode: torch.optim.AdamW(weights[mode], lr=1e-3, weight_decay=0.01) for mode in modes}
    metrics = {mode: torch.zeros(3, 2, dtype=torch.float64, device=dev) for mode in modes[1:]}
    frequency = 10000 ** (-torch.arange(0, dim, 2, device=dev).float() / dim)
    angles = torch.arange(args.tokens, device=dev)[:, None] * frequency
    sin, cos = angles.sin(), angles.cos()

    for _ in range(args.steps):
        # Every trajectory sees identical BF16-representable Q/K/V and target.
        q, k, v, target = [torch.randn(shape, device=dev, dtype=torch.bfloat16) for _ in range(4)]
        for mode in modes:
            weight, log_scale = weights[mode]
            old = [p.detach().clone() for p in (weight, log_scale)]
            x, y = [t.detach().to(torch.float32 if mode == "fp32" else torch.bfloat16).requires_grad_()
                    for t in (q, k)]
            if mode == "fp32":
                a, b = reference(x, y, weight, log_scale, sin, cos)
            else:
                a, b = qknorm_rope_scale(x, y, weight, log_scale, sin, cos,
                                         output_format=mode, tuning_policy=None if args.autotune else False)
                if mode == "mxfp8":
                    a, b = a.dequantize(), b.dequantize()
            # Identical FP32 attention math in every arm isolates the prologue.
            scores = (a.float() @ b.float().transpose(-2, -1)) * (dim ** -0.5)
            prediction = scores.softmax(-1) @ v.float()
            (prediction - target.float()).square().mean().backward()
            grads = torch.cat([t.grad.float().reshape(-1) for t in (x, y)])
            optim[mode].step()
            optim[mode].zero_grad(set_to_none=True)
            updates = [(p.detach() - p0).flatten() for p, p0 in zip((weight, log_scale), old)]
            if mode == "fp32":
                oracle = (grads, *updates)
                continue
            for row, (value, expected) in enumerate(zip((grads, *updates), oracle)):
                metrics[mode][row, 0] += (value - expected).double().square().sum()
                metrics[mode][row, 1] += expected.double().square().sum()

    for mode, sums in metrics.items():
        percentages = (sums[:, 0] / sums[:, 1]).sqrt().mul(100).tolist()
        print(f"{dim:3} {mode:6} " + " ".join(f"{v:8.3f}%" for v in percentages), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--autotune", action="store_true", help="Use RTX first-hit tuning for forward and backward")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    print("D   output      dQ/dK   Δaffine  ΔlogScale (relative L2, FP32 reference)", flush=True)
    for head_dim in (32, 64, 128):
        measure(head_dim, args)
