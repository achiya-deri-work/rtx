"""Torch-only ceiling study. Run with PYTHONPATH=.:tests python -P ..."""

import json
import sys
from pathlib import Path

import torch
from test_situ_eden import quant46, rotate

from benchmarks.check_situ_rotations import directions, reference, stats
from benchmarks.compare_situ_experts import sample
from benchmarks.reference_ms_eden import finalize_scales, prepare_extended
from rtx._nvfp4_mlp_reference import quant8, situ
from rtx.experimental_ms_eden_mlp import DEFAULT


def fp8(x):
    return quant8(x.reshape(-1, x.shape[-1])).reshape_as(x)


def decoded(t, square=False):
    outer = t.abs().amax() / 1536
    return quant46(t.flatten(0, -2), outer, square).reshape_as(t), outer


def estimate(data, ids, inv, dy, axis, dw, square=False):
    x, g, w, weights = (t.float() for t in data)
    r = x.abs().amax(-1, keepdim=True).clamp(2**-12, 2**12).sqrt()
    a, fa = decoded(x / r)
    a, r = a[ids], r[ids]
    g, fg = decoded(g, square)
    w, fw = decoded(w, square)
    pre = (a @ g.mT) * r
    z = quant46(situ(*pre.chunk(2, -1), DEFAULT)[0], 1 / 16, False)
    _, dg, du = situ(*pre.bfloat16().float().chunk(2, -1), DEFAULT)
    route = weights[..., None]

    def product(u, v, f, size):
        # Uniforms and signs stay paired across recipes.
        s = 2 * (torch.rand(128, device=x.device) >= 0.5).float() - 1
        noise = torch.rand((*u.shape[:-1], u.shape[-1] // 16), device=x.device)
        if size == "mx":
            return fp8(u) @ fp8(v.mT).mT
        if size:
            u = rotate(u, s, size)
            v = quant46(rotate(v.mT, s, size), f * 32, False).mT
        blocks = prepare_extended(u)
        sf, outer = finalize_scales(blocks.corrected_scales, noise)
        return (blocks.values * (sf.float() * outer)[..., None]).reshape_as(u) @ v

    # Approximate the calibration bound with the decoded peak. Cast G once.
    dy = dy.bfloat16().float()[ids]
    dd = product(
        dy.mT, z * route, z.abs().amax() * route.abs().amax() * 12 / (4 * 448 * 32), dw
    )
    p = product(dy, w, fw, axis)
    dr = (p * z).sum(-1)
    dp = torch.cat((p * route * dg * r, p * route * du * r), -1)
    dx = (product(dp, g, fg, axis) / r).bfloat16().float().flatten(0, 1)[inv].sum(1)
    return dx, product(dp.mT, a, fa, dw), dd, dr


@torch.no_grad()
def main():
    result = {}
    for d, c in [(512, 512), (768, 1280)]:
        data, ids, inv, dy = sample(4, c, 2, d, 128)
        for case in ["normal", "sparse", "channel_spikes"]:
            for seed in range(8):
                torch.manual_seed(312 + seed)
                dy.normal_()
                data[0].normal_()
                if case == "sparse":
                    dy[torch.rand(len(dy), device="cuda") > 0.15] = 0
                if case == "channel_spikes":
                    dy[:, ::97] *= 16
                ref = reference(data, ids, inv, dy)
                for name, args in {
                    "128": (128, 128),
                    "16": (16, 16),
                    "short_dw": (128, 16),
                    "mx_dw": (16, "mx"),
                    "square_weights": (0, 16, True),
                }.items():
                    torch.manual_seed(801 + seed)
                    hyp = estimate(data, ids, inv, dy, *args)
                    values = torch.stack(
                        [
                            stats(a, b)
                            for a, b in zip(
                                (*hyp, directions(hyp)),
                                (*ref, directions(ref)),
                                strict=True,
                            )
                        ]
                    )
                    result.setdefault(f"{d}_{case}_{name}", []).append(values.tolist())
            print(d, case, flush=True)
            Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
