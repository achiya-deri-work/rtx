"""Separate tie addition, initial selection and repair on real E128 scores."""

import argparse
import json
from pathlib import Path

import torch

from .parallel_qb import build, hard, ref


def compare(x):
    n, e = x.shape

    def apply(x):
        return x + ref._deterministic_tie_break(n, e, device=x.device, magnitude=1e-7)

    def price(z):
        q = torch.zeros(e, device=x.device)
        for _ in range(5):
            cutoff = (z - q).topk(5, dim=1).values[:, -1:]
            q = (z - cutoff).topk(1025, dim=0).values[-1]
        return (z - q).topk(4, dim=1).indices

    compiled = hard._compile_body(apply, (x,))
    u = apply(x)
    v = compiled(x)
    init = build(x, 1, fast=False)
    a = ref.dual_price_assignment(x, top_k=4)[0]
    b = hard._initialize_native(x, 4, 5, "native_warp_fused", 256)[0]
    c = init.initialize_op(x)[0]
    d = price(v)
    orig = init(x)
    rr = ref.repair_balanced_assignment(x, c, rounds=64)
    tie = apply(torch.zeros_like(x))
    actual = compiled(torch.zeros_like(x))
    diff = (tie != actual).any(1)
    assert torch.equal(a, b) and torch.equal(c, d) and torch.equal(rr, orig)
    return {
        "first_different_tie_row": int(diff.nonzero()[0]),
        "num_different_rows": int(diff.sum()),
        "first_int32_overflow": (2**31 - 1) // (1103515245 % 104729) + 1,
        "max_score_delta": float((u - v).abs().max()),
        "initial_id_differences": int((a != c).sum()),
        "same_tie_selection_differences": int((c != d).sum()),
        "same_start_repair_differences": int((rr != orig).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        t = torch.load(args.src, map_location="cuda", weights_only=True)
        assert t["e"] == 128
        data = [compare(z["x"]) for z in (t["batches"][0][0], t["batches"][-1][-1])]
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
