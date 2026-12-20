"""Optional 4.9 grouped operator probe and prepared, kernel-only SM120 trial."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

from benchmarks.cute49_trials import graph, measure


def discover(root):
    import cutlass

    cutlass.__path__.append(str(root / "operators/cutlass"))
    import cutlass.operators as ops

    e, m = 36, 512
    offsets = torch.arange(1, e + 1, dtype=torch.int32, device="cuda") * m

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    counts = {}
    for leg, n, k in [("gate", 256, 768), ("down", 768, 128)]:
        for fmt in ("bf16", "mxfp8", "nvfp4"):

            def operand(rows, weight, fmt=fmt, k=k):
                fp4 = fmt == "nvfp4"
                shape = (e, rows, k // (2 if fp4 else 1))
                dtype = {
                    "bf16": torch.bfloat16,
                    "mxfp8": torch.float8_e4m3fn,
                    "nvfp4": torch.float4_e2m1fn_x2,
                }[fmt]
                x = empty(shape, dtype)
                x = x.mT if weight else x.flatten(0, 1)
                if fmt == "bf16":
                    return x
                mode = (
                    ops.ScaleMode.Blockwise1x16 if fp4 else ops.ScaleMode.Blockwise1x32
                )
                sf = empty(
                    (e * rows, k // (16 if fp4 else 32)),
                    torch.float8_e4m3fn if fp4 else torch.float8_e8m0fnu,
                )
                return ops.ScaledOperand(
                    x,
                    sf.view(e, -1) if weight else sf,
                    mode,
                    ops.ScaleSwizzleMode.Swizzle32x4x4,
                )

            ep = None
            if fmt == "nvfp4":
                ep = ops.PerGroupScaleEpilogueArguments(
                    global_scale_a=torch.ones(e, device="cuda"),
                    global_scale_b=torch.ones(e, device="cuda"),
                )
            args = ops.IndexPtrGroupedGemmArguments(
                A=operand(m, False),
                B=operand(n, True),
                out=empty((e * m, n), torch.bfloat16),
                offsets=offsets,
                offsets_along="m",
                accumulator_type=torch.float32,
                epilogue=ep,
            )
            # SM100 is a metadata-only positive control. Never launch a foreign target.
            row = {
                target: len(list(ops.get_operators(args, target_sm=target)))
                for target in ("120a", "100a")
            }
            row["unfiltered"] = len(list(ops.get_operators(args)))
            print(leg, fmt, row)
            counts[f"{leg}_{fmt}"] = row
        mode = ops.ScaleMode.Blockwise1x32
        swizzle = ops.ScaleSwizzleMode.Swizzle32x4x4

        def mx(shape, rows, mode=mode, swizzle=swizzle):
            return ops.ScaledOperand(
                empty(shape, torch.float8_e4m3fn),
                empty((rows, e * m // 32), torch.float8_e8m0fnu),
                mode,
                swizzle,
            )

        dw = ops.IndexPtrGroupedGemmArguments(
            A=mx((n, e * m), n),
            B=mx((e * m, k), k),
            out=empty((e, n, k), torch.bfloat16),
            offsets=offsets,
            offsets_along="k",
            offsets_value_divisibility=16,
            accumulator_type=torch.float32,
        )
        counts[leg + "_dw"] = {
            t: len(ops.get_operators(dw, target_sm=t)) for t in ("120a", "100a")
        }
    return {"version": ops.__version__, "matches": counts}


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr = ct.c_void_p
    lib.grouped_create.argtypes = [ct.c_int] * 5 + [ptr] * 6
    lib.grouped_create.restype = ptr
    lib.grouped_run.argtypes = [ptr, ptr]
    lib.grouped_run.restype = ct.c_int
    lib.grouped_destroy.argtypes = [ptr]
    lib.grouped_destroy.restype = None
    return lib


def trial(lib, m, n, k, quick):
    from rtx.configs.nvfp4 import NVFP4Problem, NVFP4QuantConfig
    from rtx.configs.pingpong import pingpong_config
    from rtx.fp4 import _empty_nvfp4_scales, _packed_fp4_view
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_gemm
    from rtx.kernels.nvfp4_quant import compile_nvfp4_dual_quant

    e = 36
    x, w = (
        torch.randn((r, k), device="cuda", dtype=torch.bfloat16) for r in (e * m, e * n)
    )
    ref = x.new_empty((e * m, n))
    block = lib.grouped_block()
    if block == 32:
        from rtx.configs.mxfp8 import MXFP8Problem, MXFP8QuantConfig
        from rtx.kernels.mxfp8_moe_prepared import compile_expert_packed_gemm
        from rtx.kernels.mxfp8_quant import compile_mxfp8_dual_quant

        q = MXFP8QuantConfig(
            scale_layout="mma128", quant_math="fp32", quant_amax="fp32"
        )
        ax, aw = (t.new_empty(t.shape, dtype=torch.float8_e4m3fn) for t in (x, w))
        sx, sw = (
            x.new_empty((r // 128, k // 128, 512), dtype=torch.float8_e8m0fnu)
            for r in (e * m, e * n)
        )
        compile_mxfp8_dual_quant(e * m, e * n, k, q)(x, w, ax, aw, sx, sw)
        gemm = compile_expert_packed_gemm(e, MXFP8Problem(m, n, k), pingpong_config())
        inputs = (ax, aw, sx.view(e * m, -1), sw.view(e * n, -1), ref, ref)
    elif block == 16:
        factors = torch.ones(2, device="cuda")
        q = NVFP4QuantConfig(
            scale_layout="mma128",
            values_per_lane=8,
            load_bits=128,
            packed_store_bits=32,
        )
        ax, aw = (x.new_empty((r, k // 2), dtype=torch.uint8) for r in (e * m, e * n))
        sx, sw = (_empty_nvfp4_scales(r, k, q, x.device) for r in (e * m, e * n))
        compile_nvfp4_dual_quant(e * m, e * n, k, q)(
            x, w, ax, aw, sx, sw, factors[:1], factors[1:]
        )
        cfg = pingpong_config(fp4=True, tile_k=256 if k % 256 == 0 else 128)
        gemm = compile_nvfp4_gemm(
            NVFP4Problem(m, n, k), cfg, experts=e, outer_factor_mode="pair"
        )
        inputs = (_packed_fp4_view(ax), _packed_fp4_view(aw), sx, sw, ref, factors)
    else:
        raise RuntimeError("unexpected scale block")
    runs = {"base": graph(lambda: gemm(*inputs))}
    stream = torch.cuda.current_stream().cuda_stream
    plans = []
    outputs = {}
    errors = {}
    try:
        for idx, name in enumerate(("coop_m", "ping_m", "coop_n", "ping_n")):
            out = outputs[name] = torch.full_like(ref, float("nan"))
            p = lib.grouped_create(
                idx,
                e,
                m,
                n,
                k,
                ax.data_ptr(),
                aw.data_ptr(),
                sx.data_ptr(),
                sw.data_ptr(),
                out.data_ptr(),
                stream,
            )
            if not p:
                raise RuntimeError("grouped_create")
            plans.append(p)

            def run(p=p):
                if lib.grouped_run(p, stream):
                    raise RuntimeError("grouped_run")

            runs[name] = graph(run)
            rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            errors[name] = rel
            print(m, n, k, name, rel)
            if not rel < 0.004:
                raise ValueError("CUTLASS and RTX disagree")
        result = measure(runs, 8, quick)
        print(result["median_us"])
        return dict(block=block, shape=[e, m, n, k], relative_l2=errors, **result)
    finally:
        torch.cuda.synchronize()
        for p in plans:
            lib.grouped_destroy(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cutlass", type=Path)
    ap.add_argument("library", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("requires SM120")
    torch.manual_seed(604)
    data = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "operators": discover(args.cutlass),
        "trials": [],
    }
    lib = library(args.library)
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in (512, 1536):
            for leg, n, k in (("gate", 256, 768), ("down", 768, 128)):
                shapes = [("forward", m, n, k)]
                if lib.grouped_block() == 32:
                    shapes.extend([("dx", m, k, n), ("dw", n, k, m)])
                for phase, *shape in shapes:
                    row = trial(lib, *shape, args.quick)
                    data["trials"].append(dict(leg=leg, phase=phase, **row))
                    args.output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
