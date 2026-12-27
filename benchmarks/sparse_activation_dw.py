"""Move the routed down dW operand into SwiGLU. Isolated H256 CUDA graph probe."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from benchmarks.profile_sparse_moe import compiled, measure
from benchmarks.sparse_swiglu import capture, separate
from rtx._grouped_lowp import _expert_mm
from rtx._nvfp4_moe import _gate, _swiglu_down_dual
from rtx.fp4 import _outer_tensor_scale
from rtx.kernels.mxfp8_moe_saved import Derivative
from rtx.kernels.mxfp8_saved import launch, load_bf4, store_bf4
from rtx.kernels.mxfp8_saved_dw import exchange, put, transpose_tile


@dataclass(frozen=True)
class Product:
    experts: int
    groups: int
    peaks: bool

    @cute.jit
    def __call__(self, pre, args, m: Int32, h: Int32, stream):
        grid = (h // 32, m // (32 * self.groups), self.experts)
        self.kernel(pre, *args, m, h).launch(
            grid=grid, block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, pre, product, pt, spt, maxima, m, h):
        tile, panel, expert = cute.arch.block_idx()
        group = panel * self.groups
        buf = exchange(self.groups)
        lane = cute.arch.lane_idx()
        row = cute.arch.warp_idx() * 4 + lane // 8
        col = lane % 8 * 4
        peak = Int32(0)
        for sub in cutlass.range_constexpr(self.groups):
            r = expert * m + (group + sub) * 32 + row
            off = r * 2 * h + tile * 32 + col
            gate = load_bf4(pre, off)
            up = load_bf4(pre, off + h)
            values = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                v = gate[j] / (Float32(1) + cute.exp(-gate[j])) * up[j]
                values[j] = Float32(BFloat16(v))
                if cutlass.const_expr(self.peaks):
                    peak = cutlass.max(peak, values[j].bitcast(Int32) & 0x7FFFFFFF)
            store_bf4(product, r * h + tile * 32 + col, values)
            put(buf, row, col, values, sub)
        if cutlass.const_expr(self.peaks):
            peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
            if lane == 0:
                t = (expert * (m // 32) + group) // self.groups * (h // 32) + tile
                maxima[t * 8 + cute.arch.warp_idx()] = peak.bitcast(Float32)
        cute.arch.sync_threads()
        transpose_tile(
            buf, pt, spt, expert * m * h, tile * 32, group, m, False, self.groups
        )


def graphs(pre, dh, groups, down=None, peaks=False, dual=False):
    e, m, h = dh.shape
    if h != 256 or m % 128 or pre.shape != (e, m, 2 * h):
        raise ValueError("Expected H256 experts with complete 128-token tiles")

    def pair(rows, cols):
        return [
            pre.new_empty((e, rows, n), dtype=torch.uint8) for n in (cols, cols // 32)
        ]

    pt, spt = pair(h, m)
    dp = pair(m, 2 * h)
    dpt = pair(2 * h, m)
    keepalive = []
    if groups and not dual:
        product = torch.empty_like(dh)
        count = e * m * h // (128 * groups)
        op_f = Product(e, groups, peaks)
        maxima = dh.new_empty((count,), dtype=torch.float32) if peaks else product

        keepalive.append(maxima)

        def forward():
            launch(op_f, m, h, pre, product, pt, spt, maxima)
            return product
    else:

        @compiled
        def forward():
            g, u = pre.float().chunk(2, -1)
            return (torch.nn.functional.silu(g) * u).bfloat16()

    if down is not None:
        weight_scale = _outer_tensor_scale(down, "power2")
        keepalive.append(weight_scale)

        @compiled
        def project(p, src):
            factors = torch.cat((_outer_tensor_scale(src, "power2"), weight_scale))
            return _expert_mm(p, down, factors)

        def with_projection():
            product = forward()
            return product, project(product, maxima)

        if dual:
            f, (pt, spt, output) = capture(_swiglu_down_dual, pre, down, weight_scale)
            pt = pt.view(torch.uint8)
            p = None
        elif groups:
            f, (p, output) = capture(with_projection)
        else:
            # Let Inductor fuse SiLU, product and the scale reduction as in training.
            f, (p, output) = capture(compiled(separate), pre, down, weight_scale)
        extra = (output,)
    else:
        f, p = capture(forward)
        extra = ()
    op = Derivative(e, False, 2, dense_product=True, prepared_product=bool(groups))

    def backward():
        # Only the control consumes the BF16 product during backward.
        saved = pre if groups else p
        launch(op, m, h, dh, pre, pre, saved, saved, *dp, *dpt, pt, spt)

    b, _ = capture(backward)
    return f, b, (p, pt, spt, *dp, *dpt, *extra), keepalive


@torch.no_grad()
def study(args):
    x, gu, down, ids, _, inv, _ = torch.load(
        args.fixture, weights_only=True, map_location="cuda"
    )
    pre = _gate(
        x,
        gu,
        ids,
        inv,
        torch.cat([_outer_tensor_scale(t, "power2") for t in (x, gu)]),
        "amax",
    )
    torch.manual_seed(841)
    dh = torch.randn_like(pre[..., :256], memory_format=torch.contiguous_format)
    a, b = [
        graphs(
            pre,
            dh,
            groups,
            down if args.with_down else None,
            args.peaks,
            args.dual and bool(groups),
        )
        for groups in (0, args.groups)
    ]

    def step(arm):
        arm[0].replay()
        arm[1].replay()

    for i in range(2):
        if i:
            pre.mul_(0.75)
            dh.neg_()
        step(a)
        step(b)
        if args.peaks:
            torch.testing.assert_close(
                b[3][0].amax(), b[2][0].float().abs().amax(), rtol=0, atol=0
            )
        for k, (l, r) in enumerate(zip(a[2], b[2], strict=True)):
            if r is None and k == 0 and args.dual:
                # Dual packing never writes the intermediate BF16 product.
                continue
            if l.is_floating_point() and not torch.isfinite(l).all():
                raise FloatingPointError(k)
            if not torch.equal(l, r):
                raise AssertionError((k, (l != r).sum().item()))
        if not i:
            original = pre.clone()
    pre.copy_(original)
    dh.neg_()
    result = {}
    for name, left, right in [
        ("forward", a[0].replay, b[0].replay),
        ("backward", a[1].replay, b[1].replay),
        ("combined", lambda: step(a), lambda: step(b)),
    ]:
        row = measure(
            left,
            right,
            metadata={
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "shape": list(dh.shape),
                "groups": None if args.dual else args.groups,
                "dual": args.dual,
                "exact": True,
                "with_down": args.with_down,
                "peaks": args.peaks,
                "compiled_through_down": args.with_down,
                "A": "Inductor SwiGLU + derivative with product transpose",
                "B": "NVFP4 row power2 and MXFP8 dW"
                if args.dual
                else "CuTe SwiGLU with product transpose + derivative",
            },
            repeats=128,
        )
        print(name, row["summary"])
        result[name] = row
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--dual", action="store_true", help="Direct NVFP4 row power2 and MXFP8 packing"
    )
    parser.add_argument("--with-down", action="store_true")
    parser.add_argument(
        "--peaks", action="store_true", help="Reduce block maxima during activation"
    )
    parser.add_argument("--groups", type=int, choices=[1, 2, 4], default=4)
    args = parser.parse_args()
    if args.dual and (not args.with_down or args.peaks or args.groups != 4):
        parser.error("--dual requires --with-down and no peaks or group overrides")
    if args.peaks and not args.with_down:
        parser.error("--peaks requires --with-down")
    with torch.cuda.stream(torch.cuda.Stream()):
        study(args)
