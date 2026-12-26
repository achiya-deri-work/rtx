"""Check the hidden route gradient and quantify dW scale underflow at fixed draws."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.compare_nvfp4_packed_gemm import decode, row_major_scales
from benchmarks.compare_situ_experts import sample
from rtx.experimental_situ_eden import _join, _product
from rtx.experimental_situ_moe import (
    _token_dw,
    _weighted_outer,
    situ_eden_routed_experts,
)


def stats(x, y):
    x, y = x.float().flatten(), y.float().flatten()
    return [
        float((x - y).norm() / y.norm()),
        torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
    ]


def run(e, c, k, d, h):
    a, ids, inv, dy = sample(e, c, k, d, h)
    x, gu, w, v = a
    out = situ_eden_routed_experts(x, gu, w, (ids, v, inv))
    # Decode the saved forward operands before either backward consumes them.
    qz, sz, fz = out.grad_fn.saved_tensors[11:14]
    z = decode(qz, row_major_scales(sz, e * c, h, "mma128"), fz).view(e, c, h)
    torch.manual_seed(212)
    ref = torch.autograd.grad(out, a, dy)
    torch.manual_seed(212)
    h_out = situ_eden_routed_experts(x, gu, w, (ids, v, inv), route_gradient="hidden")
    hyp = torch.autograd.grad(h_out, a, dy)
    answer = {
        "shape": [e, c, k, d, h],
        "vs_output": [stats(g, r) for g, r in zip(hyp, ref, strict=True)],
        "sweep": [],
    }
    with torch.no_grad():
        n = e * c * d // 16
        torch.manual_seed(212)
        draws = torch.rand(
            512 + n + dy.numel() // 16 + 2 * e * c * h // 8, device="cuda"
        )
        sw = draws[:128]
        q, t = _token_dw(dy.bfloat16(), ids.int().flatten(), sw, e, 32, 16)
        for scale in (1.0, 0.125, 0.03125):
            weight = v * scale
            ideal = dy[ids].mT @ (z * weight[..., None])
            row = {"multiplier": scale}
            for name, f in (("fixed", fz), ("calibrated", _weighted_outer(sz, weight))):
                partner, sb, sa, factors = _join(
                    qz,
                    sz,
                    f,
                    sw,
                    t,
                    t.amax().float().reshape(1),
                    draws[512 : 512 + n].view_as(t),
                    "partner_z",
                    16,
                    16,
                    True,
                    e,
                    weight.flatten(),
                )
                got = _product(q, partner, sa, sb, factors, [], "plain", 16, False, e)[
                    0
                ].view_as(w)
                row[name] = stats(got, ideal)
                if name == "calibrated" and scale == 1.0:
                    assert torch.equal(got, hyp[2])
                    row["output"] = stats(ref[2], ideal)
            answer["sweep"].append(row)
    print(answer, flush=True)
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    results = [
        run(*s)
        for s in [
            (32, 512, 4, 512, 128),
            (36, 1280, 6, 768, 128),
            (60, 1024, 4, 768, 256),
        ]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
