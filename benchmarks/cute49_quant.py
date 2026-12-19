"""Test CuTe 4.9 FP4 conversion and warp-transposed BF16 quantization."""

import json
import sys
from pathlib import Path

import cutlass
import torch
from cutlass import BFloat16, Float32, Int16, Uint16, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from benchmarks.cute49_trials import build, graph, measure, signature
from rtx.kernels import nvfp4_quant as nv
from rtx.kernels.mxfp8_quant import MXFP8QuantConfig, compile_mxfp8_transposed_quant
from rtx.kernels.mxfp8_warp_reblock import WarpReblock


class Decode(nv.NVFP4QuantKernel):
    @cute.jit
    def _decode_native_pair(self, packed):
        bits = nvvm.cvt_e2m1x2_byte_to_bf16x2(packed)
        return Float32(Uint16(bits).bitcast(BFloat16)), Float32(
            Uint16(bits >> 16).bitcast(BFloat16)
        )


class Both(Decode):
    @cute.jit
    def _quantize_pair(self, value0, value1):
        pair = nvvm.cvt_f32x2_to_f4x2(
            value1, value0, cutlass.Float4E2M1FN, rnd=nvvm.FPRoundingMode.RN
        )
        return Int16(pair)


def fp4(x, policy):
    n, k = x.shape
    cfg = nv.NVFP4QuantConfig(
        values_per_lane=8,
        load_bits=128,
        packed_store_bits=32,
        block_scale_selection=policy,
        adaptive_reuse_packed=True,
        adaptive_decode="native",
        scale_layout="row_major",
    )
    out = x.new_empty((n, k // 2), dtype=torch.uint8)
    scales = x.new_empty((n, k // 16), dtype=torch.float8_e4m3fn)
    outer = torch.tensor([0.0137], device="cuda")
    for name, cls in (
        ("base", nv.NVFP4QuantKernel),
        ("decode", Decode),
        ("both", Both),
    ):
        fn = cute.compile(
            cls(n, k, cfg),
            nv._fake_bf16(n, k),
            nv._fake_packed(n, k),
            nv._fake_scales(n, k, cfg.scale_layout),
            nv._fake_tensor_scale(),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=f"--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 -v --maxrregcount={cfg.maxrregcount}'",
        )
        yield name, lambda fn=fn: fn(x, out, scales, outer), (out, scales)


def bf16(x, layout):
    n, k = x.shape
    out = x.new_empty((k, n), dtype=torch.float8_e4m3fn)
    native = layout == "mma128"
    shape = (k // 128, n // 128, 512) if native else (k, n // 32)
    scales = x.new_empty(shape, dtype=torch.float8_e8m0fnu)
    for name, options in (
        ("base", {}),
        ("async", {"transposed_load_engine": "cp_async", "transposed_smem_padding": 8}),
        (
            "async0",
            {"transposed_load_engine": "cp_async", "transposed_smem_padding": 0},
        ),
        (
            "async64",
            {
                "transposed_load_engine": "cp_async",
                "transposed_tile_rows": 64,
                "transposed_smem_padding": 8,
            },
        ),
        ("register64", {"transposed_tile_rows": 64}),
    ):
        cfg = MXFP8QuantConfig(
            quant_math="fp32",
            quant_amax="fp32",
            load_bits=32,
            quant_store_bits=32,
            scale_layout=layout,
            **options,
        )
        fn = compile_mxfp8_transposed_quant(k, n, cfg)
        yield name, lambda fn=fn: fn(x, out, scales), (out, scales)
    a, sa = [t.view(torch.uint8).flatten() for t in (out, scales)]
    # With h=0 every warp takes the BF16 leg of the saved-product kernel.
    for w in (4, 8):
        fn = build(
            WarpReblock(native, k, warps=w),
            (x.flatten(), (a, sa, a, a, sa, sa), n, 0),
            "base",
        )
        yield str(w), fn, (out, scales)


def compare(family, n, k, policy, quick):
    x = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[-1, ::17] *= 20
    owners, runs = [], {}
    for name, run, outputs in family(x, policy):
        owners.append(run)
        for t in outputs:
            t.view(torch.uint8).fill_(len(owners))
        g = graph(run)
        digest = signature(*outputs)
        if name == "base":
            ref = digest
        assert digest == ref, name
        runs[name] = g
    return measure(runs, 6, quick)


if __name__ == "__main__":
    torch.manual_seed(107)
    record = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for family, policies in (
            (bf16, ("mma128", "row_major")),
            (fp4, ("four_over_six", "mse5", "lsq1")),
        ):
            if family == fp4 and "--bf16" in sys.argv:
                continue
            for policy in policies:
                for n, k in [(2048, 768), (16384, 2048)]:
                    name = f"{family.__name__}-{policy}-{n}-{k}"
                    print(name, flush=True)
                    record[name] = compare(family, n, k, policy, "--quick" in sys.argv)
                    print(record[name]["speedup"], flush=True)
                    Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")
