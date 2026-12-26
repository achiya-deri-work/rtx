"""H128 routed bank update with two NVFP4 layouts and no BF16 weight store."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _alloc
from rtx.kernels.expert_adamw import ExpertAdamW, div, fma, read_f4, write_f4
from rtx.kernels.mxfp8_saved import launch, load_bf4

from .situ_directional import Directional


@cute.jit
def update4(x, g, m, v, i, scalars):
    w = read_f4(x, i)
    grad = load_bf4(g, i)
    first, second = read_f4(m, i), read_f4(v, i)
    clip, decay, step, correction = scalars
    new = cute.make_rmem_tensor(4, Float32)
    mean = cute.make_rmem_tensor(4, Float32)
    sq = cute.make_rmem_tensor(4, Float32)
    for j in cutlass.range_constexpr(4):
        u = grad[j] * clip
        mean[j] = fma(Float32(0.9), first[j], fma(Float32(-0.9), u, u))
        sq[j] = fma(Float32(0.95), second[j], fma(Float32(-0.95), u * u, u * u))
        denom = div(cute.sqrt(sq[j]), correction) + Float32(1e-8)
        new[j] = fma(-decay, w[j], w[j]) - div(step * mean[j], denom)
    write_f4(x, i, new)
    write_f4(m, i, mean)
    write_f4(v, i, sq)
    words = cute.make_rmem_tensor(2, Uint32)
    for j in cutlass.range_constexpr(2):
        words[j] = nvvm.inline_ptx_hl(
            "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Uint32],
            read_only_args=[new[2 * j + 1], new[2 * j]],
        )
    return words


@dataclass(frozen=True)
class AdamPack(Directional):
    staged: bool = False

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args).launch(
            grid=(n // 4096, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.jit
    def encode(self, words, outer):
        lane = cute.arch.lane_idx()
        f, a = self.fit(words, outer, 16)
        sel = Uint32(0x3276) if lane & 1 else Uint32(0x5410)
        for j in cutlass.range_constexpr(4):
            other = cute.arch.shuffle_sync_bfly(words[j], 1)
            words[j] = nvvm.inline_ptx_hl(
                "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
                write_only_types=[Uint32],
                read_only_args=[words[j], other, sel],
            )
        self.swap(words, 0, 1, 2, lane)
        self.swap(words, 2, 3, 2, lane)
        self.swap(words, 0, 2, 4, lane)
        self.swap(words, 1, 3, 4, lane)
        b, h = self.fit(words, outer, 8)
        return f, a, b, h

    @cute.kernel
    def kernel(self, x, args):
        grad, first, second, rates, outer, peaks, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        wid = tid // 32
        k, m = self.width, self.rows
        rows = x.shape[0] // k
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        row = wid // 4 * 16 + lane % 16
        col = wid % 4 * 16 + lane // 16 * 8
        scalars = read_f4(rates, 0)
        alloc = cutlass.memory.SmemAllocator()
        words = cute.make_rmem_tensor(4, Uint32)
        if cutlass.const_expr(self.staged):
            stage = alloc.allocate_tensor(
                Uint32, cute.make_layout(2048), byte_alignment=128
            )
            for j in cutlass.range_constexpr(2):
                u = tid // 16 + j * 32
                v = tid % 16 * 4
                w = update4(x, grad, first, second, (r0 + u) * k + c0 + v, scalars)
                for i in cutlass.range_constexpr(2):
                    stage[u * 32 + ((v // 2 + i) ^ ((u % 8) * 4))] = w[i]
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(4):
                words[i] = stage[row * 32 + ((col // 2 + i) ^ ((row % 8) * 4))]
        else:
            # Four neighboring lanes cover a contiguous 16-value row.
            # The two halves of the warp exchange 4-tuples within a row.
            for j in cutlass.range_constexpr(2):
                u = wid // 4 * 16 + lane // 4 + 8 * j
                v = wid % 4 * 16 + lane % 4 * 4
                w = update4(x, grad, first, second, (r0 + u) * k + c0 + v, scalars)
                for i in cutlass.range_constexpr(2):
                    words[j * 2 + i] = w[i]
            buf = cute.make_rmem_tensor(4, Uint32)
            # Target lane L needs source lanes 4*(L%8)+2*(L//16)+{0,1}
            # and the lower/upper 8 rows selected by bit 3 of L.
            for i in cutlass.range_constexpr(2):
                src = (lane % 8) * 4 + lane // 16 * 2 + i
                for j in cutlass.range_constexpr(2):
                    lo = cute.arch.shuffle_sync(words[j], src)
                    hi = cute.arch.shuffle_sync(words[j + 2], src)
                    buf[i * 2 + j] = hi if lane & 8 else lo
            for j in cutlass.range_constexpr(4):
                words[j] = buf[j]
        peak = Int32(0)
        for j in cutlass.range_constexpr(4):
            peak = cutlass.max(peak, Int32(words[j] & 0x7FFF))
            peak = cutlass.max(peak, Int32((words[j] >> 16) & 0x7FFF))
        peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
        if lane == 0:
            peaks[block * 16 + wid] = (peak << 16).bitcast(Float32)
        f, a, b, h = self.encode(words, outer[0])
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        space = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1))
        )
        sc = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 16), stride=(256, 16, 1))
        )
        space[0, wid, lane ^ ((wid % 4) * 4)] = f
        space[1, wid, bw ^ ((wid // 4) * 4)] = b
        if lane < 16:
            sc[0, wid, lane] = a
        if bw < 16:
            sc[1, wid, bw] = h
        cute.arch.sync_threads()
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)
        f = space[0, local // 16 * 4 + part, loc]
        b = space[1, part * 4 + local // 16, loc]
        dest = self.forward_row(r0 + local, rows) * k + c0 + chunk * 8
        dest2 = self.backward_row(r0, c0 + local, rows) * m + r0 % m + chunk * 8
        nvvm.inline_ptx_hl(
            self.forward_store, read_only_args=[forward.iterator + dest // 2, f]
        )
        nvvm.inline_ptx_hl(
            self.backward_store, read_only_args=[backward.iterator + dest2 // 2, b]
        )
        if tid < 64:
            a = Uint32(0)
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[0, tid // 16 * 4 + j, tid % 16] << (j * 8)
                h |= sc[1, j * 4 + tid // 16, tid % 16] << (j * 8)
            at = self.scale_offset(self.forward_row(r0 + tid, rows) * k + c0, k)
            of = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            nvvm.inline_ptx_hl(
                self.forward_scale_store, read_only_args=[sf.iterator + at, a]
            )
            nvvm.inline_ptx_hl(
                self.backward_scale_store, read_only_args=[sb.iterator + st, h]
            )


class RoutedWriter:
    """One weight bank. Persistent operands are refreshed only on committed updates."""

    def __init__(self, w, gate, mode, panel=128):
        w = w.detach()
        e, m, k = w.shape
        if (
            mode not in ("current", "separate", "fused", "staged")
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.data_ptr() % 16
            or w.numel() == 0
            or k % 128
            or m % 128
            or (m != 256 if gate else k != 128)
            or type(panel) is not int
            or panel < 0
            or panel % 128
            or (panel and (k if gate else m) % panel)
            or w.numel() >= 2**31
        ):
            raise ValueError("Expected contiguous aligned H128 BF16 banks")
        self.mode = mode
        self.master = w.float()
        self.m = torch.zeros_like(self.master)
        self.v = torch.zeros_like(self.master)
        self.model = w.clone() if mode in ("current", "separate") else None
        self.peaks = (
            w.new_empty(w.numel() // 128)
            if self.model is not None
            else self.master.new_empty(w.numel() // 256)
        )
        self.pack = Directional(m, k, gate, True, panel)
        self.writer = AdamPack(m, k, gate, True, panel, mode == "staged")
        self.layouts = (*_alloc(w, e * m, k), *_alloc(w, e * k, m))
        self.outer = w.abs().amax().float().clamp_min_(1e-20).reshape(1)
        self.next = self.outer.clone()
        self.outer.mul_(1 / 1536 if mode == "current" else 1 / 768)
        self.violation = self.outer.new_zeros(1, dtype=torch.bool)
        self.encode(w)

    def encode(self, w):
        launch(
            self.pack,
            w.numel() // w.shape[-1],
            w.shape[-1],
            w,
            self.outer,
            *self.layouts,
        )

    @torch.no_grad()
    def step(self, g, rates):
        if (
            g.shape != self.master.shape
            or g.device != self.master.device
            or g.dtype != torch.bfloat16
            or not g.is_contiguous()
            or g.data_ptr() % 8
            or rates.dtype != torch.float32
            or rates.numel() != 4
            or rates.device != g.device
            or not rates.is_contiguous()
            or rates.data_ptr() % 16
        ):
            raise ValueError("Invalid writer gradient or update scalars")
        if self.mode != "current":
            torch.mul(self.next, 1 / 768, out=self.outer)
        if self.model is None:
            launch(
                self.writer,
                g.numel(),
                1,
                self.master,
                g,
                self.m,
                self.v,
                rates,
                self.outer,
                self.peaks,
                *self.layouts,
            )
        else:
            launch(
                ExpertAdamW(collect_peaks=True),
                g.numel(),
                1,
                self.master,
                g,
                self.m,
                self.v,
                self.model,
                rates,
                self.peaks,
            )
        self.next.copy_(self.peaks.amax().float().clamp_min(1e-20))
        if self.mode == "current":
            torch.mul(self.next, 1 / 1536, out=self.outer)
        self.violation.logical_or_(~(self.next <= self.outer * 1792))
        if self.model is not None:
            self.encode(self.model)
