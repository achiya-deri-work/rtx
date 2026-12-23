"""Numerical ablation of the non-gradient partner in SiTU down dW. No timing."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rtx._nvfp4_mlp_reference import quant4, situ
from rtx.experimental_ms_eden_mlp import forward_config

from .reference_ms_eden import finalize_scales, prepare_extended


def eden(t, uniform):
    blocks = prepare_extended(t)
    scales, outer = finalize_scales(blocks.corrected_scales, uniform)
    return (blocks.values * scales.float().unsqueeze(-1) * outer).view_as(t)


def run(seed, stress):
    torch.manual_seed(seed)
    m, d, h = 2048, 768, 256

    def rand(*shape, std=1.0):
        return (torch.randn(*shape, device="cuda") * std).bfloat16()

    x, gu = rand(m, d), rand(2 * h, d, std=0.02)
    rand(d, h, std=0.02)
    dy = rand(m, d, std=0.01)
    if stress:
        x[::32] *= 12
    cfg = forward_config(h, four_over_six=True)
    c = cfg.gate_up
    p = (
        quant4(x, c, c.x_scale_region_rows)
        @ quant4(gu, c, c.weight_scale_region_rows).T
    )
    product = situ(*p.chunk(2, -1), cfg)[0].bfloat16()
    decoded = quant4(product, cfg.down, cfg.down.x_scale_region_rows)
    had = torch.ones(1, 1, device=x.device)
    for _ in range(7):
        had = torch.cat((torch.cat((had, had), 1), torch.cat((had, -had), 1)), 0)
    had *= 128**-0.5
    rtn = replace(
        c,
        quant=replace(c.quant, block_scale_selection="amax"),
        tensor_scale_mode="exact",
    )
    ref = dy.T.float() @ product.float()

    def nmse(t, r):
        return (t - r).square().sum() / r.square().sum()

    report = {
        "seed": seed,
        "stress": stress,
        "source_nmse": nmse(dy.T.float() @ decoded, ref).item(),
    }
    for source, values in (("bf16", product.float()), ("forward_decoded", decoded)):
        target = dy.T.float() @ values
        gen = torch.Generator(device=x.device).manual_seed(seed + 900)
        totals = {}
        single = {}
        for _ in range(64):
            signs = (
                2 * torch.randint(0, 2, (128,), device=x.device, generator=gen) - 1
            ).float()

            def rotate(t, sign=signs):
                return ((t.float().reshape(-1, 128) * sign) @ had).view(t.shape)

            g = eden(
                rotate(dy.T), torch.rand(d, m // 16, device=x.device, generator=gen)
            )
            b = rotate(values.T)
            for key, operand in (
                (
                    "both_eden",
                    eden(b, torch.rand(h, m // 16, device=x.device, generator=gen)),
                ),
                ("gradient_only", quant4(b, rtn, h)),
                ("gradient_plus_46", quant4(b, c, h)),
            ):
                y = g @ operand.T
                totals[key] = totals.get(key, 0) + y
                single[key] = single.get(key, 0) + nmse(y, target)
        report[source] = {
            key: {
                "mean_one_draw_nmse": float(single[key] / 64),
                "avg64_nmse": float(nmse(t / 64, target)),
                "avg64_original_nmse": float(nmse(t / 64, ref)),
            }
            for key, t in totals.items()
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = []
    for seed in (711, 712, 713):
        for stress in (False, True):
            results.append(run(seed, stress))
            print(seed, stress, flush=True)
            args.output.write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
