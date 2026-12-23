"""Paired synthetic SiTU regression. Fixed teacher, changing tokens and held-out MSE."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_situ_eden import SiTUSchedule, situ_eden

LEGACY = SiTUSchedule(keep_derivative=False, row_restore=False)


def dense(x, gu, w):
    g, u = (x.float() @ gu.float().T).chunk(2, 1)
    z = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(u / 25))
    return z @ w.float().T


def run(seed, stress):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    # Matched local recovery around a perturbed teacher, both projections
    # trainable. No conflation of token randomness with estimator draws.
    k, h = 256, 256
    teacher = [0.04 * rand(2 * h, k), 0.04 * rand(k, h)]
    initial = [t + 0.01 * rand(*t.shape) for t in teacher]

    def batch(m):
        x = rand(m, k).bfloat16()
        if stress:
            x[::32] *= 6
        return x, dense(x, *teacher)

    val = batch(2048)
    batches = [batch(512) for _ in range(100)]
    history = {}
    for alpha in (None, 0.0, 0.5, 1.0, "row"):
        torch.manual_seed(seed + 1000)
        params = [p.clone().requires_grad_() for p in initial]
        opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01, fused=True)

        def predict(x, params=params, alpha=alpha):
            gu, w = (p.bfloat16() for p in params)
            if alpha is None:
                return dense(x, gu, w).bfloat16().float()
            if alpha == "row":
                return situ_eden(
                    x, gu, w, alpha=0.5, square=False, schedule=LEGACY
                ).float()
            return situ_eden(
                x, gu, w, alpha=alpha, square=True, schedule=LEGACY
            ).float()

        def loss(out, target):
            return (out - target).square().mean() / target.square().mean()

        arm = []
        for i in range(len(batches) + 1):
            if i % 25 == 0:
                with torch.no_grad():
                    x, y = val
                    arm.append(
                        {
                            "step": i,
                            "native": float(loss(predict(x), y)),
                            "common": float(
                                loss(dense(x, *(p.bfloat16() for p in params)), y)
                            ),
                        }
                    )
            if i < len(batches):
                x, y = batches[i]
                opt.zero_grad(set_to_none=True)
                loss(predict(x), y).backward()
                opt.step()
        history["dense" if alpha is None else str(alpha)] = arm
    print(seed, stress, {k: v[-1] for k, v in history.items()}, flush=True)
    return {"seed": seed, "stress": stress, "history": history}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    rows = [run(seed, stress) for seed in (711, 712, 713) for stress in (False, True)]
    opts.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
