"""Paired trained-block measurements with fresh gate/up packing on both sides."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.profile_sparse_moe import compiled, measure
from benchmarks.sparse_swiglu import capture, rel
from rtx._nvfp4_moe import _gate, _gate_glu, prepared
from rtx.fp4 import _outer_tensor_scale
from rtx.routing import BalancedRouting


def compare(ref, candidate):
    if not torch.isfinite(candidate).all() or not torch.isfinite(ref).all():
        raise FloatingPointError("nonfinite block result")
    return {
        "changed": int((ref != candidate).sum()),
        "relative": rel(candidate, ref),
        "max_abs": float((candidate.float() - ref.float()).abs().max()),
    }


def direct(x, gu, down, ids, w, inv, outer, down_factors, act):
    """Optimistic forward with a fixed product scale from a prior replay."""
    from rtx._nvfp4_moe import _config, _gate_impl, _run
    from rtx.configs.nvfp4 import NVFP4Problem
    from rtx.configs.pingpong import pingpong_config
    from rtx.fp4 import _empty_nvfp4_scales, _packed_fp4_view
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_gemm
    from rtx.kernels.nvfp4_quant import compile_nvfp4_quant
    from rtx.kernels.nvfp4_swiglu import PackSwiGLU

    pre, product, codes, scales = _gate_impl(
        x,
        gu,
        ids,
        inv,
        outer[:2],
        "amax",
        None,
        None,
        None,
        None,
        act,
        down_factors[:1],
    )
    e, m, h = product.shape
    d = down.size(1)
    cfg = PackSwiGLU.config
    aw = down.new_empty((e * d, h // 2), dtype=torch.uint8)
    sw = _empty_nvfp4_scales(e * d, h, cfg, down.device)
    compile_nvfp4_quant(e * d, h, cfg)(down.view(-1, h), aw, sw, down_factors[1:])
    out = down.new_empty((e * m, d))
    compile_nvfp4_gemm(
        NVFP4Problem(m, d, h),
        pingpong_config(fp4=True, tile_k=256),
        experts=e,
        outer_factor_mode="pair",
    )(_packed_fp4_view(codes), _packed_fp4_view(aw), scales, sw, out, down_factors)
    shape = (x.size(0), d, e, ids.size(1), inv.size(1), h)
    (y,) = _run(
        shape,
        _config(inv.size(1)),
        "nvfp4_combine",
        [x, gu.flatten(0, 1), down.flatten(0, 1), ids, w, inv, out],
    )
    return y, pre, product, codes, scales


def run(args):
    x, gu, down, ids, w, inv, dy = torch.load(
        args.fixture, weights_only=True, map_location="cuda"
    )
    outer = torch.cat(
        (
            torch.tensor([1 / 32], device=x.device),
            _outer_tensor_scale(gu, "power2"),
            _outer_tensor_scale(down, "power2"),
        )
    )
    act = args.activation
    meta = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "activation": act,
        "x": list(x.shape),
        "gu": list(gu.shape),
        "ids": list(ids.shape),
        "outer": outer.tolist(),
    }
    results = {"metadata": meta}

    def separate(x, gu, ids, inv, scales):
        pre = _gate(x, gu, ids, inv, scales, "amax")
        gate, up = pre.float().chunk(2, -1)
        if act == "situ":
            p = (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (up / 25).tanh())
        else:
            p = F.silu(gate) * up
        return pre, p.bfloat16(), p.abs().amax()

    with torch.no_grad():
        a, (pre, p, peak) = capture(compiled(separate), x, gu, ids, inv, outer[:2])

        def epilogue(x, gu, ids, inv, scales):
            pre, product, peaks = _gate_glu(x, gu, ids, inv, scales, act)
            return pre, product, peaks.amax()

        b, (post, q, peak_b) = capture(compiled(epilogue), x, gu, ids, inv, outer[:2])
        torch.testing.assert_close(peak, peak_b, rtol=5e-7, atol=0)
        results["peaks"] = [float(peak), float(peak_b)]
        results["pre"] = compare(pre, post)
        results["product"] = compare(p, q)
        print("gate", results["pre"], results["product"])
        if "gate" in args.scope:
            results["gate"] = measure(a.replay, b.replay, metadata=meta, repeats=128)
            print("gate", results["gate"]["summary"])
        args.output.write_text(json.dumps(results, allow_nan=False))

    leaves = (x, gu, down, w)

    def make(mode):
        def call(z, g, d, weights):
            return prepared(
                z,
                g,
                d,
                BalancedRouting(ids, weights, inv),
                outer=outer,
                activation=act,
                swiglu_pack=mode,
            )

        return compiled(call)

    ref, fused = make("separate"), make("epilogue")
    if "direct" in args.scope:
        from rtx.kernels.nvfp4_quant import compile_nvfp4_quant
        from rtx.kernels.nvfp4_swiglu import PackSwiGLU

        with torch.no_grad():
            factors = torch.cat((_outer_tensor_scale(peak, "power2"), outer[2:]))
            a, y = capture(ref, *leaves)
            b, (z, saved, prod, codes, scales) = capture(
                direct, x, gu, down, ids, w, inv, outer, factors, act
            )
            expected_codes = torch.empty_like(codes)
            expected_scales = torch.empty_like(scales)
            compile_nvfp4_quant(codes.size(0), p.size(-1), PackSwiGLU.config)(
                p.flatten(0, 1), expected_codes, expected_scales, factors[:1]
            )
            for left, right in (
                (pre, saved),
                (p, prod),
                (codes, expected_codes),
                (scales.view(torch.uint8), expected_scales.view(torch.uint8)),
            ):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            results["direct"] = measure(a.replay, b.replay, metadata=meta, repeats=96)
            results["direct"]["quality"] = compare(y, z)
            results["direct"]["supplied_product_scale"] = float(factors[0])
            print("direct", results["direct"]["summary"], results["direct"]["quality"])
            args.output.write_text(json.dumps(results, allow_nan=False))
    for scope in ("forward", "train"):
        if scope not in args.scope:
            continue
        if scope == "train":
            for t in leaves:
                t.requires_grad_()

            def vjp(fn):
                y = fn(*leaves)
                return (y, *torch.autograd.grad(y, leaves, dy))

            a, expected = capture(vjp, ref)
            b, actual = capture(vjp, fused)
        else:
            with torch.no_grad():
                a, y = capture(ref, *leaves)
                b, z = capture(fused, *leaves)
            expected, actual = (y,), (z,)
        quality = {
            name: compare(t.detach(), u.detach())
            for name, t, u in zip(
                ("output", "dx", "dgu", "ddown", "droute"), expected, actual
            )
        }
        print(scope, quality)
        results[scope] = measure(
            a.replay, b.replay, metadata=meta, repeats=32 if scope == "train" else 96
        )
        results[scope]["quality"] = quality
        print(scope, results[scope]["summary"])
        args.output.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scope",
        nargs="+",
        choices=("gate", "forward", "train", "direct"),
        default=["gate", "forward", "train"],
    )
    parser.add_argument("--activation", choices=("silu", "situ"), default="silu")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
