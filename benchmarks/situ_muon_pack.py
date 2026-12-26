"""Fuse two independent H128 NVFP4 weight fits into the last exact Muon GEMM."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.expert_adamw import fma
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import FullMomentum, stream_write_f4
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import _block_max

from .situ_adam_pack import AdamPack
from .situ_directional import Directional
from .situ_h128_muon import Schedule, _iterate, solve


@dataclass(frozen=True)
class MuonPack(BF16Apply):
    codec: AdamPack | None = None
    fit_unroll: int = 1

    def __post_init__(self):
        super().__post_init__()
        if (
            (self.hidden, self.columns, self.publish_unroll) != (128, 2, 8)
            or self.codec is None
            or self.fit_unroll not in (1, 2, 4)
        ):
            raise ValueError("Expected H128 64x128 publication")
        if self.codec.gate == self.down or (self.codec.rows, self.codec.width) != (
            (self.width, 128) if self.down else (256, self.width)
        ):
            raise ValueError("Inconsistent Muon bank")

    @cute.jit
    def publish(
        self,
        prefetched,
        sm,
        b,
        r,
        c,
        nc: cutlass.Constexpr,
        master,
        packed,
        peaks,
        rates,
    ):
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32
        k, m = self.codec.width, self.codec.rows
        n = master.shape[0]
        rows = n // k
        r0 = b * (self.hidden * self.width // k) + r * 64
        c0 = c * 64
        # The last peak slot is read-only through this grid. Finalize replaces
        # it after every CTA has packed against the same preceding maximum.
        outer = peaks[n // 1024] * Float32(1 / 768)
        high = Int32(0)
        decay, step = rates[0], rates[1]
        # Rounded direction -> rounded weight. Each lane owns both words it
        # overwrites. No other thread reads them before the barrier below.
        for t in cutlass.range_constexpr(8):
            u = t * 8 + warp
            off = u * 64 + ((lane * 2) ^ ((u % 8) * 4))
            values = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(2):
                word = sm[off + j]
                dir0 = Float32(Uint16(word).bitcast(BFloat16))
                dir1 = Float32(Uint16(word >> 16).bitcast(BFloat16))
                lo = fma(step, dir0, prefetched[t, 2 * j] * decay)
                hi = fma(step, dir1, prefetched[t, 2 * j + 1] * decay)
                high = cutlass.max(high, lo.bitcast(Int32) & 0x7FFFFFFF)
                high = cutlass.max(high, hi.bitcast(Int32) & 0x7FFFFFFF)
                values[2 * j], values[2 * j + 1] = lo, hi
                sm[off + j] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Uint32],
                    read_only_args=[hi, lo],
                )
            stream_write_f4(master, (r0 + u) * k + c0 + lane * 4, values)
        high = nvvm.redux_sync(high, nvvm.ReductionKind.MAX, Int32(-1))
        if lane == 0:
            tile = cute.arch.block_idx()[0]
            peaks[b * (self.width // 8) + tile * 8 + warp] = Float32(
                BFloat16(high.bitcast(Float32))
            )
        cute.arch.sync_threads()

        # Word ranges in the retired three-stage GEMM allocation:
        # 0:4096 BF16 pairs, 4096:6144 payloads, 6144:7168 scale codes.
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        for part in cutlass.range(4, unroll=self.fit_unroll):
            row = part * 16 + lane % 16
            col = warp * 8 + lane // 16 * 4
            words = cute.make_rmem_tensor(4, Uint32)
            for j in cutlass.range_constexpr(4):
                words[j] = sm[row * 64 + ((col + j) ^ ((row % 8) * 4))]
            f, a, d, h = self.codec.encode(words, outer)
            fi = part * 8 + warp
            bi = warp * 4 + part
            sm[4096 + fi * 32 + (lane ^ ((warp % 4) * 4))] = f
            sm[5120 + bi * 32 + (bw ^ (part * 4))] = d
            if lane < 16:
                sm[6144 + fi * 16 + lane] = a
            if bw < 16:
                sm[6656 + bi * 16 + bw] = h
        cute.arch.sync_threads()
        # Four contiguous eight-value chunks per direction per thread.
        for j in cutlass.range_constexpr(4):
            row = tid // 16 + j * 16
            chunk = tid % 16
            part = chunk // 2
            loc = (row % 16 + chunk % 2 * 16) ^ ((part % 4) * 4)
            f = sm[4096 + (row // 16 * 8 + part) * 32 + loc]
            at = self.codec.forward_row(r0 + row, rows) * k + c0 + chunk * 8
            nvvm.inline_ptx_hl(
                self.codec.forward_store, read_only_args=[packed.iterator + at // 2, f]
            )
            row = tid // 8 + j * 32
            chunk = tid % 8
            part = chunk // 2
            loc = (row % 16 + chunk % 2 * 16) ^ (part * 4)
            d = sm[5120 + (row // 16 * 4 + part) * 32 + loc]
            at = self.codec.backward_row(r0, c0 + row, rows) * m + r0 % m + chunk * 8
            nvvm.inline_ptx_hl(
                self.codec.backward_store,
                read_only_args=[packed.iterator + n // 2 + at // 2, d],
            )
        if tid < 128:
            row = tid % 64
            half = tid // 64
            a, h = Uint32(0), Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sm[6144 + (row // 16 * 8 + half * 4 + j) * 16 + row % 16] << (
                    j * 8
                )
                h |= sm[6656 + (tid // 16 * 4 + j) * 16 + tid % 16] << (j * 8)
            at = self.codec.forward_row(r0 + row, rows) * k + c0 + half * 64
            bt = self.codec.backward_row(r0, c0 + tid, rows) * m + r0 % m
            nvvm.inline_ptx_hl(
                self.codec.forward_scale_store,
                read_only_args=[
                    packed.iterator + n + self.codec.scale_offset(at, k),
                    a,
                ],
            )
            nvvm.inline_ptx_hl(
                self.codec.backward_scale_store,
                read_only_args=[
                    packed.iterator + n + n // 16 + self.codec.scale_offset(bt, m),
                    h,
                ],
            )


@dataclass(frozen=True)
class Finish:
    @cute.jit
    def __call__(self, x, args, n: Int32, k: Int32, stream):
        self.kernel(x, args, n).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, peaks, args, n: Int32):
        outer, flag = args
        top = _block_max(peaks, Int32(0), n)
        if cute.arch.thread_idx()[0] == 0:
            factor = peaks[n] * Float32(1 / 768)
            value = top.bitcast(Float32)
            outer[0] = factor
            peaks[n] = cute.arch.fmax(value, Float32(1e-20), nan=True)
            if not (value <= factor * Float32(1792)):
                flag[0] = Int32(1)


class MuonWriter:
    """One H128 weight bank. The final peak slot belongs to the next update."""

    def __init__(self, w, gate, mode, panel):
        w = w.detach()
        e, m, k = w.shape
        width = k if gate else m
        n = w.numel()
        if (
            not w.is_cuda
            or not w.is_contiguous()
            or w.dtype != torch.bfloat16
            or w.data_ptr() % 16
            or width not in (768, 1024)
            or (m != 256 if gate else k != 128)
            or type(panel) is not int
            or panel < 0
            or panel % 128
            or (panel and width % panel)
            or mode not in ("separate", "loop", "double", "full")
            or not 0 < n < 2**30
        ):
            raise ValueError("Expected D768 or D1024 H128 physical banks")
        self.mode = mode
        self.master = w.float()
        self.m = torch.zeros_like(self.master)
        self.model = w.clone() if mode == "separate" else None
        self.payload = w.new_empty(n + n // 8, dtype=torch.uint8)
        f, b, s, t = self.payload.split([n // 2, n // 2, n // 16, n // 16])
        self.layouts = (
            f.view(e * m, k // 2),
            s.view(torch.float8_e4m3fn).view(e * m, k // 16),
            b.view(e * k, m // 2),
            t.view(torch.float8_e4m3fn).view(e * k, m // 16),
        )
        self.peaks = self.master.new_empty(n // 1024 + 1)
        self.next = self.peaks[-1:]
        self.next.copy_(w.abs().amax().float().clamp_min(1e-20))
        self.outer = self.next * (1 / 768)
        self.violation = w.new_zeros(1, dtype=torch.int32)
        self.pack = Directional(m, k, gate, True, panel)
        self.encode(w)
        if self.model is not None:
            self.summaries = w.new_empty(n // 128)
        else:
            self.gram = SymGram(
                rows=128,
                width=width,
                tall=not gate,
                bf16=True,
                stages=3,
                k_step=32,
                single_barrier=True,
            )
            self.poly = SymGram(rows=128, width=128, bf16=True, poly=True)
            self.apply = BF16Apply(
                down=not gate, width=width, hidden=128, stages=3, single_barrier=True
            )
            self.final = MuonPack(
                down=not gate,
                width=width,
                hidden=128,
                stages=3,
                single_barrier=True,
                publish_unroll=8,
                codec=AdamPack(m, k, gate, True, panel),
                fit_unroll={"loop": 1, "double": 2, "full": 4}[mode],
            )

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
    def step(self, g, rates, clip):
        if (
            g.shape != self.master.shape
            or g.dtype != torch.bfloat16
            or g.data_ptr() % 8
            or rates.numel() != 2
            or rates.dtype != torch.float32
            or clip.numel() != 1
            or clip.dtype != torch.float32
            or any(
                t.device != self.master.device or not t.is_contiguous()
                for t in (g, rates, clip)
            )
        ):
            raise ValueError("Invalid H128 Muon gradient or rates")
        look = torch.empty_like(g)
        launch(FullMomentum(), g.numel(), 1, self.m, g, clip, look)
        x = look.view(-1, 128, g.shape[-1]) if self.pack.gate else look
        if self.model is not None:
            solve(
                x,
                self.master,
                self.model,
                self.summaries,
                rates,
                schedule=Schedule(gram_k=32),
            )
            torch.mul(self.next, 1 / 768, out=self.outer)
            self.next.copy_(self.summaries.amax().float().clamp_min(1e-20))
            self.violation.bitwise_or_((~(self.next <= self.outer * 1792)).int())
            self.encode(self.model)
        else:
            denom = torch.linalg.vector_norm(
                x if self.pack.gate else x.mT, dim=(-1, -2), keepdim=True
            ).clamp_min_(1e-7)
            _iterate(
                x,
                self.master,
                self.payload,
                self.peaks,
                rates,
                denom,
                self.gram,
                self.poly,
                self.apply,
                self.final,
                8,
            )
            launch(
                Finish(), g.numel() // 1024, 1, self.peaks, self.outer, self.violation
            )
