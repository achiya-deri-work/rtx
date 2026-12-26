"""Publish the two corrected gradient maxima directly from the E32 derivative.

One hidden GEMM tile clears the two FP32 words. The derivative starts after
all tiles have finished. Every 16-value group contributes the *rounded* BF16
scale to a warp reduction. Unsigned maximum has the same order as the scan
on nonnegative values. Consumers only read after the derivative grid exits.
"""

import operator
from dataclasses import dataclass
from functools import lru_cache

import cutlass
import torch
from cutlass import Float4E2M1FN, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor

from rtx.experimental_situ_eden import _check_buffers, _product_fake
from rtx.fp4 import _check_sm12x, _packed_fp4_view
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Codec
from rtx.kernels.situ_eden_adjoint import CorrectedDerivative
from rtx.kernels.situ_eden_peaks import _warp_max

from . import situ_e32_gemm as gemm
from . import situ_e32_overlap as pair


class ClearHidden(gemm.SmallHidden):
    store = gemm.SmallHidden.store_glu

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        scale, peaks = factors
        self.store(acc, coords, out, scale, tile, group, partials)
        tid = cute.arch.thread_idx()[0] % 128
        if (tile[0] == 0) & (tile[2] == 0) & (tid < 2):
            peaks[tid] = Float32(0)


@lru_cache(maxsize=4)
def compile_hidden(c, low):
    p = gemm.problem("hidden", c)
    cfg = gemm.pingpong_config(fp4=True, tile_k=256 if low else 128)
    op = ClearHidden(p, cfg, outer_factor_mode="pair", experts=32)
    op.glu_scratch_elems = 4
    if low:
        op.blocks = min(128, op.blocks)

    def matrix(t, r, k):
        return cute.runtime.make_fake_tensor(t, (r, k), stride=(k, 1), assumed_align=16)

    def vector():
        return cute.runtime.make_fake_tensor(
            Float32, (2,), stride=(1,), assumed_align=4
        )

    return cute.compile(
        op,
        matrix(Float4E2M1FN, 32 * c, 512),
        matrix(Float4E2M1FN, 4096, 512),
        gemm.gemm._fake_nvfp4_scales(32 * c, 512, cfg),
        gemm.gemm._fake_nvfp4_scales(4096, 512, cfg),
        matrix(Float32, 32 * c, 128),
        (vector(), vector()),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@dataclass(frozen=True)
class MaxDerivative(CorrectedDerivative):
    cta: bool = False
    unroll_dw: bool = True
    encode = Codec.wide_eden

    @cute.jit
    def __call__(self, dz, args, m: Int32, h: Int32, stream):
        eq, pre, sx, sw, qx, tx, qw, tw, route, z, scales, peaks = args
        nested = (eq, pre, sx, sw, qx, (tx, peaks), qw, (tw, peaks), route, z, scales)
        self.kernel(dz, nested, m, h).launch(
            grid=(m // 32, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def wide_eden(
        self,
        values,
        signs,
        packed,
        tmp,
        start,
        rotate: cutlass.Constexpr = True,
        presigned: cutlass.Constexpr = False,
    ):
        scales, peaks = tmp
        bits = self.encode(values, signs, packed, scales, start, rotate, presigned)
        high = _warp_max(bits)
        tid = cute.arch.thread_idx()[0]
        publish = tid % 32 == 0
        if cutlass.const_expr(self.cta):
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout(8)
            )
            if publish:
                scratch[tid // 32] = high
            cute.arch.sync_threads()
            if tid < 32:
                high = _warp_max(scratch[tid % 8])
            publish = tid == 0
        if publish:
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[peaks.iterator + int(presigned), high],
            )
        if cutlass.const_expr(self.cta):
            cute.arch.sync_threads()
        return bits


def outputs(x, mode):
    return _product_fake(*x[:5], x[5:], mode, 16, False, 32, 16, True)


def primary(x, mode, kind):
    a, b, sa, sb, f, *aux = x
    m = a.shape[0]
    low = kind.endswith("_low")
    kind = kind.removesuffix("_low")
    _check_sm12x(a.device)
    u, bf, fp, code = torch.uint8, torch.bfloat16, torch.float32, torch.float8_e4m3fn
    _check_buffers(
        a.device,
        x,
        [
            ((m, 256), u),
            ((4096, 256), u),
            ((m, 32), code),
            ((4096, 32), code),
            ((2,), fp),
            ((m,), fp),
            ((m, 256), bf),
            ((128,), fp),
            ((128,), fp),
            ((m, 64), u),
            ((m, 8), code),
        ],
    )
    if (
        m not in (16384, 32768)
        or any(t.data_ptr() % 16 for t in x[:4])
        or aux[1].data_ptr() % 32
        or aux[2].data_ptr() % 16
        or aux[4].data_ptr() % 8
        or mode not in ("adjoint_paired_fma", "adjoint_paired_stream")
        or kind not in ("warp", "cta", "loop", "block")
    ):
        raise ValueError("Expected aligned E32 H128 paired hidden operands")
    out = outputs(x, mode)
    dz = a.new_empty((m, 128), dtype=fp)
    peaks = a.new_empty(2, dtype=fp)
    compile_hidden(m // 32, low)(
        _packed_fp4_view(a),
        _packed_fp4_view(b),
        sa.view(m // 128, 4, 1024),
        sb.view(32, 4, 1024),
        dz,
        (f, peaks),
    )
    op = MaxDerivative(
        "paired",
        32,
        threads=256,
        vpl=16,
        capacity=m // 32,
        route_dot=True,
        refine=True,
        rotation_size=16,
        reuse_gate=True,
        wide_loads=True,
        stream_reads=mode == "adjoint_paired_stream",
        cta=kind in ("cta", "block"),
        unroll_dw=kind in ("warp", "cta"),
    )
    launch(op, m, 128, dz, *aux[:4], *out, *aux[4:], peaks)
    return [*out, peaks]


@torch.library.custom_op(
    "rtx_study::e32_max_pair", mutates_args=(), device_types="cuda"
)
def max_pair(
    w: list[Tensor], x: list[Tensor], mode: str, first: bool, kind: str
) -> list[Tensor]:
    if len(x) != 11 or len(w) != 5:
        raise ValueError("Expected paired E32 products")
    out = x[0].new_empty((16384, 128), dtype=torch.bfloat16)
    run = pair.weight_op(w, out)
    result = []
    pair._launch_paired(
        lambda: result.extend(primary(x, mode, kind)),
        run,
        (*w, out),
        out.device,
        caller_first=first,
    )
    return [out, *result]


@max_pair.register_fake
def fake(w, x, mode, first, kind):
    return [*pair.fake(w, x, mode, first), x[0].new_empty(2, dtype=torch.float32)]


def rewrite(graph, kind):
    (p,) = graph.find_nodes(
        op="call_function", target=torch.ops.rtx_study.e32_down_pair.default
    )
    (maxima,) = graph.find_nodes(
        op="call_function",
        target=torch.ops.rtx_experimental.situ_gradient_peaks.default,
    )
    assert p.args[2].startswith("adjoint_paired") and not p.kwargs and not maxima.kwargs
    assert all(
        v.target == operator.getitem and v.args == (p, i)
        for v, i in zip(maxima.args, (2, 4), strict=True)
    )
    assert len(p.meta["val"]) == 6
    p.target = torch.ops.rtx_study.e32_max_pair.default
    p.args = (*p.args, kind)
    p.meta["val"] = [*p.meta["val"], maxima.meta["val"]]
    with graph.inserting_before(maxima):
        peak = graph.call_function(operator.getitem, (p, 6))
        peak.meta["val"] = maxima.meta["val"]
    maxima.replace_all_uses_with(peak)
    graph.erase_node(maxima)
    graph.lint()
