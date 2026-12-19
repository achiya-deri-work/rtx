"""SM120 FP4 and MXFP8 kernel comparison. Add the pinned NVIDIA example and helpers to PYTHONPATH."""

import json
import sys
from pathlib import Path

import cutlass
import torch
from cutlass import cute

import rtx
from benchmarks.cute49_trials import graph, measure
from rtx.kernels.nvfp4_gemm import (
    NVFP4GemmConfig,
    NVFP4Problem,
    _fake_nvfp4_scales,
    compile_nvfp4_gemm,
)


class Pingpong:
    def __init__(self, m, n, k, tile, epi, swizzle, mx):
        self.mx = mx
        if mx:
            from rtx_mx_pingpong import Sm120BlockScaledGemmKernelPingpong
        else:
            from rtx_scaled_pingpong import Sm120BlockScaledGemmKernelPingpong
        self.m, self.n, self.k = m, n, k
        self.mm = Sm120BlockScaledGemmKernelPingpong(
            cutlass.Float32,
            32 if mx else 16,
            (128, 128, tile),
            epi,
            swizzle_size=swizzle,
            raster_along_m=swizzle == 1,
        )
        self.sms = cutlass.utils.HardwareInfo().get_max_active_clusters(1)

    @cute.jit
    def __call__(self, a, b, sa, sb, y, factor, stream):
        aa = cute.make_tensor(
            a.iterator,
            cute.make_layout((self.m, self.k, 1), stride=(self.k, 1, self.m * self.k)),
        )
        bb = cute.make_tensor(
            b.iterator,
            cute.make_layout((self.n, self.k, 1), stride=(self.k, 1, self.n * self.k)),
        )
        cc = cute.make_tensor(
            y.iterator,
            cute.make_layout((self.m, self.n, 1), stride=(self.n, 1, self.m * self.n)),
        )
        if cutlass.const_expr(self.mx):
            self.mm(aa, bb, sa, sb, cc, self.sms, stream)
        else:
            self.mm(aa, bb, sa, sb, cc, factor, self.sms, stream)


def compare(m, n, k):
    from dataclasses import replace

    from rtx.nvfp4_inference_autotune import _NATIVE_DYNAMIC_ANCHOR

    mx = "--mx" in sys.argv
    if mx:
        from rtx.kernels.mxfp8_gemm import (
            MXFP8GemmConfig,
            MXFP8Problem,
            compile_mxfp8_gemm,
        )
        from rtx.kernels.mxfp8_quant import (
            MXFP8QuantConfig,
            _fake_quant_scales,
            compile_mxfp8_quant,
        )

        config, problem, compile_fn = (
            MXFP8GemmConfig,
            MXFP8Problem(m, n, k),
            compile_mxfp8_gemm,
        )
    else:
        config, problem, compile_fn = (
            NVFP4GemmConfig,
            NVFP4Problem(m, n, k),
            compile_nvfp4_gemm,
        )
    dtype = cutlass.Float8E4M3FN if mx else cutlass.Float4E2M1FN

    def scale_spec(r):
        return (
            _fake_quant_scales(r, k, "mma128") if mx else _fake_nvfp4_scales(r, k, cfg)
        )

    outer = torch.tensor([0.0137], device="cuda")

    def quant(rows):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        if mx:
            q = x.new_empty((rows, k), dtype=torch.float8_e4m3fn)
            sf = x.new_empty((rows // 128, k // 128, 512), dtype=torch.float8_e8m0fnu)
            compile_mxfp8_quant(rows, k, MXFP8QuantConfig(scale_layout="mma128"))(
                x, q, sf
            )
            return q, sf
        packed = rtx.quantize_nvfp4(
            x, tensor_scale=outer, config=rtx.NVFP4QuantConfig(scale_layout="mma128")
        )
        return packed.qdata, packed.scale.view(rows // 128, k // 128, 1024)

    a, b = quant(m), quant(n)
    y = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    args = (a[0], b[0], a[1], b[1], y, outer * outer)
    inputs = args[:5] if mx else args
    cfg = config(scale_layout="mma128", scale_role="tma")
    base = compile_fn(problem, cfg)
    runs = {"base": graph(lambda: base(*inputs))}
    ref = y.clone()

    def fake(dtype, r, c):
        return cute.runtime.make_fake_tensor(
            dtype, (r, c), stride=(c, 1), assumed_align=16
        )

    owners = []
    anchor = _NATIVE_DYNAMIC_ANCHOR.gemm
    variants = {"anchor1": anchor, "anchor3": replace(anchor, persistent_waves=3)}
    for atom in (2, 4):
        variants[f"atom{atom}"] = replace(
            cfg, atom_layout_m=atom, store_vec=2, stages=3
        )
    variants["persistent"] = replace(
        variants["atom4"], tiles_per_cta=4, tile_locality="same_a"
    )
    if mx:
        variants = {
            k: replace(v, stages=2)
            for k, v in variants.items()
            if k in ("atom2", "atom4", "persistent")
        }
    native = "--native" in sys.argv
    if native:
        from rtx.configs.pingpong import pingpong_config

        for tile in (128,) if mx else (128, 256):
            for raster, swizzle in (("m", 1), ("n", 1), ("n", 2)):
                variants[f"pingpong-{tile}-{raster}-{swizzle}"] = pingpong_config(
                    fp4=not mx, tile_k=tile, raster=raster, swizzle=swizzle
                )
    for label, alt in variants.items():
        reason = alt.rejection(problem)
        if reason:
            raise ValueError((label, reason))
        fn = compile_fn(problem, alt)
        owners.append(fn)
        y.fill_(float("nan"))
        runs[label] = graph(lambda fn=fn: fn(*inputs))
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
    tiles = (
        [(128, (64, 32)), (128, (32, 32))]
        if mx
        else [(128, (64, 32)), (128, (128, 128)), (256, (64, 32))]
    )
    if native:
        tiles = []
    for tile, epi, swizzle in [(k0, ep, s) for k0, ep in tiles for s in (1, 2)]:
        key = (
            f"mx-{tile}-{epi[0]}-{swizzle}" if mx else f"ext-{tile}-{epi[0]}-{swizzle}"
        )
        assert key not in runs
        fn = cute.compile(
            Pingpong(m, n, k, tile, epi, swizzle, mx),
            fake(dtype, m, k),
            fake(dtype, n, k),
            scale_spec(m),
            scale_spec(n),
            fake(cutlass.BFloat16, m, n),
            cute.runtime.make_fake_tensor(
                cutlass.Float32, (1,), stride=(1,), assumed_align=4
            ),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        owners.append(fn)
        y.fill_(float("nan"))
        runs[key] = graph(lambda fn=fn: fn(*args))
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
    result = measure(runs, 5, "--quick" in sys.argv)
    # Change values and scales in place to check captured descriptor lifetimes.
    data = a[0].view(torch.uint8)
    data.copy_(data.roll(128, 0))
    scales = a[1].view(torch.uint8)
    scales.copy_(scales.roll(1, 0))
    if not mx:
        args[-1].mul_(0.75)
    for label, g in runs.items():
        y.fill_(float("nan"))
        g.replay()
        if label == "base":
            assert not torch.equal(y, ref)
            ref = y.clone()
        else:
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
    return result


if __name__ == "__main__":
    torch.manual_seed(713)
    data = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in [(2048, 2048, 768), (8192, 4096, 1536), (16384, 768, 2048)]:
            data[str(shape)] = compare(*shape)
            print(shape, data[str(shape)]["speedup"])
            Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")
