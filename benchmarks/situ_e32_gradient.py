"""Collect both corrected scale maxima while constructing E32 gate gradients."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _check_buffers
from rtx.fp4 import _check_sm12x, _packed_fp4_view
from rtx.kernels import situ_eden_adjoint as adj
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import GradientPeaks, _warp_max

from . import situ_adjoint_peaks, situ_e32_overlap, situ_e32_tail
from .situ_axis_pairs import weight_op


@dataclass(frozen=True)
class Collect(adj.CorrectedDerivative):
    per_block: bool = False
    direct: bool = False
    unroll_dw: bool = True
    collect_peaks = True

    @cute.jit
    def __call__(self, dz, args, m: Int32, h: Int32, stream):
        blocks = m // self.width
        self.kernel(dz, args, m, h).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )
        groups = blocks if cutlass.const_expr(self.per_block) else m // 4
        if cutlass.const_expr(not self.direct):
            GradientPeaks().finish(args[-2], args[-1], groups).launch(
                grid=(2, 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.jit
    def publish(self, partial, m, h, px, pw):
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        x, w = _warp_max(px), _warp_max(pw)
        if cutlass.const_expr(self.per_block):
            warps = self.threads // 32
            peaks = cutlass.memory.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout(2 * warps)
            )
            if tid % 32 == 0:
                peaks[tid // 32] = x
                peaks[warps + tid // 32] = w
            cute.arch.sync_threads()
            if tid < 64:
                axis = tid // 32
                high = _warp_max(peaks[axis * warps + tid % warps])
                if tid % 32 == 0:
                    if cutlass.const_expr(self.direct):
                        nvvm.inline_ptx_hl(
                            "red.global.max.u32 [{$r0}], {$r1};",
                            read_only_args=[partial.iterator + axis, high],
                        )
                    else:
                        partial[axis * (m // self.width) + block] = high.bitcast(
                            Float32
                        )
        else:
            if tid % 32 == 0:
                idx = block * (self.threads // 32) + tid // 32
                partial[idx] = x.bitcast(Float32)
                partial[m // 4 + idx] = w.bitcast(Float32)


def derivative(key, c):
    layout, rows, policy = key.removesuffix("_low").split("_")
    if (
        layout not in ("warp", "block", "atomic", "loop")
        or rows not in ("16", "32")
        or policy not in ("keep", "stream")
    ):
        raise ValueError("Unknown paired reduction schedule")
    return Collect(
        "paired",
        int(rows),
        threads=int(rows) * 8,
        vpl=16,
        capacity=c,
        route_dot=True,
        refine=True,
        rotation_size=16,
        reuse_gate=True,
        wide_loads=True,
        stream_reads=policy == "stream",
        per_block=layout != "warp",
        direct=layout in ("atomic", "loop"),
        unroll_dw=layout != "loop",
    )


@torch.library.custom_op(
    "rtx_study::e32_gradient", mutates_args=(), device_types="cuda"
)
def gradient(
    w: list[torch.Tensor], x: list[torch.Tensor], mode: str, first: bool, key: str
) -> list[torch.Tensor]:
    if (
        mode not in ("adjoint_paired_stream", "adjoint_paired_fma")
        or len(w) != 5
        or len(x) != 11
    ):
        raise ValueError("Expected E32 hidden pair")
    a, b, sa, sb, f, *aux = x
    m = a.size(0)
    c = m // 32
    if m not in (16384, 32768) or w[0].shape != (16384, c // 2):
        raise ValueError("Expected E32 with 512 or 1024 slots")
    _check_sm12x(a.device)
    u, f8, bf, fp = torch.uint8, torch.float8_e4m3fn, torch.bfloat16, torch.float32
    _check_buffers(
        a.device,
        x,
        [
            ((m, 256), u),
            ((4096, 256), u),
            ((m, 32), f8),
            ((4096, 32), f8),
            ((2,), fp),
            ((m,), fp),
            ((m, 256), bf),
            ((128,), fp),
            ((128,), fp),
            ((m, 64), u),
            ((m, 8), f8),
        ],
    )
    if (
        any(t.data_ptr() % 16 for t in (a, b, sa, sb, aux[2], aux[4]))
        or aux[1].data_ptr() % 32
    ):
        raise ValueError("Unaligned adjoint inputs")
    op = derivative(key, c)
    out, *result = fake(w, x, mode, first, key)
    run = weight_op(w, out)
    dz = a.new_empty((m, 128), dtype=fp)
    partial = (
        result[-1]
        if op.direct
        else dz.new_empty(2 * m // (op.width if op.per_block else 4))
    )
    hidden = (
        situ_adjoint_peaks.compile_hidden(c, key.endswith("_low"))
        if op.direct
        else adj.compile_hidden(c, 128, 512, experts=32)
    )

    def primary():
        hidden(
            _packed_fp4_view(a),
            _packed_fp4_view(b),
            sa.view(m // 128, 4, 1024),
            sb.view(32, 4, 1024),
            dz,
            (f, partial) if op.direct else f,
        )
        launch(op, m, 128, dz, *aux[:4], *result[:-1], *aux[4:], partial, result[-1])

    _launch_paired(primary, run, (*w, out), a.device, caller_first=first)
    return [out, *result]


@gradient.register_fake
def fake(w, x, mode, first, key):
    return [
        *situ_e32_overlap.fake(w, x, mode, first),
        x[0].new_empty(2, dtype=torch.float32),
    ]


def rewrite(graph, key):
    nodes = list(
        graph.find_nodes(
            op="call_function", target=torch.ops.rtx_study.e32_down_pair.default
        )
    )
    for op in nodes:
        out = sorted(op.users, key=lambda v: v.args[1])
        assert len(out) == 6 and all(v.args == (op, i) for i, v in enumerate(out))
        (peaks,) = [
            n
            for n in out[2].users
            if n.target == torch.ops.rtx_experimental.situ_gradient_peaks.default
        ]
        assert peaks.args == (out[2], out[4]) and not peaks.kwargs and not op.kwargs
        with graph.inserting_before(op):
            situ_e32_tail.emit(
                graph,
                torch.ops.rtx_study.e32_gradient.default,
                (*op.args, key),
                [*out, peaks],
            )
        for old in (peaks, *out, op):
            graph.erase_node(old)
    graph.lint()
    return len(nodes)
