"""Single CTA grid for both H128 banks and the replicated input.

For normalized inputs only. X uses unit equalization and 2^-7, both banks
use 2^-10. The scale choices remain data dependent within each block.
Use in the isolated benchmark process only.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _overlap_square_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_overlap import FixedSquareWeights


@dataclass(frozen=True)
class Stream(FixedSquareWeights):
    stream_input = True


@dataclass(frozen=True)
class Mixed:
    gate: FixedSquareWeights
    down: FixedSquareWeights
    inputs: WarpScatter
    tokens: int
    banks: int
    order: str

    @property
    def xs(self):
        return self.tokens * self.inputs.width // 4096

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.grid(x, args, m).launch(
            grid=(self.xs + 3 * self.banks, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def grid(self, x, args, m: Int32):
        g, w, inv, eq, f = args[:5]
        b = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        if (b == 0) & (tid == 0):
            f[0] = Float32(1 / 128)
            f[1] = Float32(1 / 1024)
            f[2] = Float32(1 / 16)
            f[3] = Float32(1 / 1024)
        total = self.xs + 3 * self.banks
        if cutlass.const_expr(self.order == "mixed"):
            a = b * self.xs // total
            scatter = (b + 1) * self.xs // total != a
            block = b - a
        elif cutlass.const_expr(self.order == "last"):
            a = b - 3 * self.banks
            scatter = a >= 0
            block = b
        else:
            a = b
            scatter = b < self.xs
            block = b - self.xs
        if scatter:
            self.assign(x, inv, eq, args[13:], m, a * 16 + cute.arch.warp_idx())
        elif block < 2 * self.banks:
            self.gate.pack_block(g, (g, *args[5:9]), block)
        else:
            self.down.pack_block(w, (w, *args[9:13]), block - 2 * self.banks)

    @cute.jit
    def assign(self, x, inverse, eq, args, m, warp):
        q, s, r, index = args
        d = self.inputs.width
        row = warp // (d // 256)
        start = warp % (d // 256) * 256
        lane = cute.arch.lane_idx()
        col = start + lane % 16 * 16 + lane // 16 * 8
        local = Int32(-1)
        if lane < self.inputs.routes:
            raw = inverse[row * self.inputs.routes + lane]
            if (raw >= 0) & (raw < m * self.inputs.routes):
                local = Int32(raw)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * d + col],
        )
        if (start == 0) & (lane == 0):
            eq[row] = Float32(1)
        if (start == 0) & (local >= 0):
            r[local] = Float32(1)
            index[local] = row
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            values[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        word, scale = self.inputs.encode46(values, Float32(1 / 128), False)
        payload = cute.arch.shuffle_sync(word, lane // 2 + lane % 2 * 16)
        codes = Uint32(scale)
        codes |= cute.arch.shuffle_sync_bfly(codes, 1) << 8
        codes |= cute.arch.shuffle_sync_bfly(codes, 2) << 16
        dest = cute.arch.shuffle_sync(local, lane // 4)
        data = cute.arch.shuffle_sync(codes, lane % 4 * 4)
        if dest >= 0:
            pos = self.inputs.scale_offset(dest * d + start + lane % 4 * 64, d)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[s.iterator + pos, data]
            )
        for rank in cutlass.range_constexpr(self.inputs.routes):
            slot = cute.arch.shuffle_sync(local, rank)
            if slot >= 0:
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[
                        q.iterator + (slot * d + start) // 2 + lane * 4,
                        payload,
                    ],
                )


@torch.library.custom_op(
    "rtx_probe::one_pass_bank", mutates_args=(), device_types="cuda"
)
def pack(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    inv: torch.Tensor,
    dx: int,
    panel: int,
    order: str,
    stream: bool,
) -> list[torch.Tensor]:
    n, d = x.shape
    e = g.shape[0]
    k = inv.shape[1]
    if (
        x.dtype != torch.bfloat16
        or g.dtype != x.dtype
        or w.dtype != x.dtype
        or inv.dtype != torch.int64
        or any(t.device != x.device or not t.is_contiguous() for t in (x, g, w, inv))
        or min(n, d, e, k) < 1
        or d % 256
        or n % 128
        or k > 8
        or inv.shape != (n, k)
        or g.shape != (e, 256, d)
        or w.shape != (e, d, 128)
        or n * k % (128 * e)
        or any(t and (t % 128 or t < 0 or d % t) for t in (dx, panel))
        or order not in ("mixed", "first", "last")
        or max(
            n * d * k, g.numel(), (n * d // 4096 + 3 * e * d // 32) * (n * d // 4096)
        )
        >= 2**31
    ):
        raise ValueError("Expected aligned full balanced H128 operands")
    x, g, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, g, w))
    outs = fake(x, g, w, inv, dx, panel, order, stream)
    kernel = Stream if stream else FixedSquareWeights
    op = Mixed(
        kernel(256, d, True, True, dx),
        kernel(d, 128, False, True, panel),
        WarpScatter(d, k),
        n,
        e * d // 32,
        order,
    )
    launch(op, n, d, x, g, w, inv, *outs)
    return outs


@pack.register_fake
def fake(x, g, w, inv, dx, panel, order, stream):
    return _overlap_square_fake(x, g, w, dx, panel, True, True, 2048, True, inverse=inv)


def replace_pack(
    x,
    g,
    w,
    dx,
    panel,
    first,
    late,
    chunk,
    compiled,
    fixed,
    block_max,
    stream_input,
    inverse,
    *,
    order,
    stream,
):
    assert inverse is not None and not fixed
    return pack(x, g, w, inverse, dx, panel, order, stream)
