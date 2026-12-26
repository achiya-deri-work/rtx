"""E32 SiTU study. Keep the direct gradient arithmetic fixed."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _check_buffers
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Codec, prepare

from .situ_forward_save import GateRound, fake_finish


@dataclass(frozen=True)
class Axis(Codec):
    """Stage 64 slots in packed BF16, exchange vertically, then fit one scale per lane."""

    capacity: int
    width: int
    rounding: GateRound
    cols: int
    reverse: bool
    interleave: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        n = self.rounding.op.extra + self.rounding.second.extra
        self.mix(x, args).launch(
            grid=(m * self.width // (64 * self.cols) + n, 1, 1),
            block=(4 * self.cols, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def mix(self, x, args):
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        n = self.rounding.op.extra + self.rounding.second.extra
        tiles = 32 * self.capacity * (self.width // self.cols) // 64
        if cutlass.const_expr(self.interleave):
            before = block * n // (tiles + n)
            scales = (block + 1) * n // (tiles + n) != before
            tile = block - before
        else:
            before = block
            scales = block < n
            tile = block - n
        if scales:
            if tid < 128:
                tx, tw, mx, mw, ux, uw, sx, sw, fx, fw = args[3:]
                if before < self.rounding.op.extra:
                    self.rounding.emit(
                        tx, mx, ux, sx, fx, before, Float32(1 / 1024), False
                    )
                else:
                    self.rounding.emit(
                        tw,
                        mw,
                        uw,
                        sw,
                        fw,
                        before - self.rounding.op.extra,
                        Float32(1 / 128),
                        True,
                    )
        else:
            ids, q, s = args[:3]
            if cutlass.const_expr(self.reverse):
                tile = tiles - 1 - tile
            k = self.width
            c = self.capacity
            cols = self.cols
            row0 = tile // (k // cols) * 64
            col0 = tile % (k // cols) * cols
            row = tid // (cols // 16)
            col = tid % (cols // 16) * 16
            raw = ids[row0 + row]
            token = Int32(0)
            if (raw >= 0) & (raw < x.shape[0] // k):
                token = Int32(raw)
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[x.iterator + token * k + col0 + col],
            )
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Uint32, cute.make_layout(64 * (cols // 2))
            )
            mask = ((row // (64 // cols)) % 8) ^ ((row // 16) * 4)
            for j in cutlass.range_constexpr(8):
                scratch[row * (cols // 2) + ((col // 2 + j) ^ mask)] = words[j]
            cute.arch.sync_threads()
            col = tid // 4
            row = tid % 4 * 16
            t = cute.make_rmem_tensor(16, Float32)
            peak = Int32(0)
            for j in cutlass.range_constexpr(16):
                mask = (((row + j) // (64 // cols)) % 8) ^ ((row // 16) * 4)
                bits = scratch[(row + j) * (cols // 2) + ((col // 2) ^ mask)]
                v = Uint16(bits >> ((col % 2) * 16)).bitcast(BFloat16).to(Float32)
                t[j] = v
                peak = cutlass.max(peak, v.bitcast(Int32) & 0x7FFFFFFF)
            scale = self._e4m3_scale(peak.bitcast(Float32) / Float32(6 / 128))
            inv = Float32(128) / scale.to(Float32)
            at = (row0 // c * k + col0 + col) * c + row0 % c + row
            pair = cute.make_rmem_tensor(2, Int32)
            for j in cutlass.range_constexpr(2):
                word = Int32(0)
                for i in cutlass.range_constexpr(4):
                    l = j * 8 + 2 * i
                    word |= Int32(self._quantize_pair(t[l] * inv, t[l + 1] * inv)) << (
                        i * 8
                    )
                pair[j] = word
            nvvm.inline_ptx_hl(
                "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[q.iterator + at // 2, pair[0], pair[1]],
            )
            s[self.scale_offset(at, c)] = scale.bitcast(Uint8)


@torch.library.custom_op("rtx_study::axis_finish", mutates_args=(), device_types="cuda")
def finish(
    tx: torch.Tensor,
    tw: torch.Tensor,
    peaks: torch.Tensor,
    ux: torch.Tensor,
    uw: torch.Tensor,
    fg: torch.Tensor,
    fa: torch.Tensor,
    extra: list[torch.Tensor],
    cheap: bool,
    cols: int,
    reverse: bool,
    interleave: bool,
    inline: bool = False,
) -> list[torch.Tensor]:
    x, ids, eq = extra
    e, c = ids.shape
    n, d = x.shape
    m = e * c
    if (
        not cheap
        or (e, d) != (32, 512)
        or c not in (512, 1024)
        or m != n * 4
        or cols not in (32, 64)
    ):
        raise ValueError(
            "Expected fully assigned E32 4K/8K and normalized fixed factors"
        )
    draws = ((2,), torch.int32) if inline else ((m * 16,), torch.float32)
    _check_buffers(
        tx.device,
        [x, ids, eq, tx, tw, peaks, ux, uw, fg, fa],
        [
            ((n, d), torch.bfloat16),
            ((e, c), torch.int64),
            ((n,), torch.float32),
            ((m, 16), torch.bfloat16),
            ((e * 256, c // 16), torch.bfloat16),
            ((2,), torch.float32),
            draws,
            draws,
            ((1,), torch.float32),
            ((1,), torch.float32),
        ],
    )
    if (tx.data_ptr() | tw.data_ptr()) % 8 or (ux.data_ptr() | uw.data_ptr()) % 16:
        raise ValueError("Unaligned scale buffers")
    out = fake_finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap)
    if inline:
        from .situ_axis_rng import Inline

        start = 512 + m * 32 + n * 32
        rounding = GateRound(Inline(tx, start), Inline(tw, start + m * 16))
    else:
        rounding = GateRound(
            *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
        )
    launch(
        Axis(c, d, rounding, cols, reverse, interleave),
        m,
        d,
        x if x.data_ptr() % 32 == 0 else x.clone(),
        ids,
        *out[4:],
        tx,
        tw,
        *peaks.split(1),
        ux,
        uw,
        *out[:4],
    )
    return out


@finish.register_fake
def fake(
    tx, tw, peaks, ux, uw, fg, fa, extra, cheap, cols, reverse, interleave, inline=False
):
    return fake_finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap)
