"""E32 per-matrix normalization with direct MXFP8-source or NVFP4 writeback."""

from dataclasses import replace

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.expert_adamw import fma, read_f4, write_f4
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import FullMomentum, NormalizeBF16
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.expert_muon_rms import MatrixEnergy, RMSPublish, matrix_scale
from rtx.kernels.mxfp8_saved import launch, load_bf4

from . import train_situ_muon_exact as exact
from .situ_adam_pack import AdamPack
from .situ_muon_pack import Finish

adam = exact.adam


class RMSPack(AdamPack):
    """Update a 64x64 tile and fit two NVFP4 layouts before leaving shared memory."""

    @cute.kernel
    def kernel(self, x, args):
        direction, partial, rates, peaks, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        block = cute.arch.block_idx()[0]
        k, m = self.width, self.rows
        rows = x.shape[0] // k
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        scale = matrix_scale(partial, block // 16)
        outer = peaks[x.shape[0] // 1024] * Float32(1 / 768)
        alloc = cutlass.memory.SmemAllocator()
        stage = alloc.allocate_tensor(
            Uint32, cute.make_layout(2048), byte_alignment=128
        )
        maxima = alloc.allocate_tensor(Int32, cute.make_layout(16))
        top = Int32(0)
        for t in cutlass.range_constexpr(2):
            u = tid // 16 + t * 32
            v = tid % 16 * 4
            i = (r0 + u) * k + c0 + v
            w = read_f4(x, i)
            d = load_bf4(direction, i)
            out = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                out[j] = fma(rates[1], d[j] * scale, w[j] * rates[0])
            write_f4(x, i, out)
            for j in cutlass.range_constexpr(2):
                pair = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Uint32],
                    read_only_args=[out[2 * j + 1], out[2 * j]],
                )
                stage[u * 32 + ((v // 2 + j) ^ ((u % 8) * 4))] = pair
                top = cutlass.max(top, Int32(pair & 0x7FFF))
                top = cutlass.max(top, Int32((pair >> 16) & 0x7FFF))
        top = nvvm.redux_sync(top, nvvm.ReductionKind.MAX, Int32(-1))
        if lane == 0:
            maxima[wid] = top
        cute.arch.sync_threads()
        if tid < 4:
            p = cutlass.max(maxima[tid], maxima[tid + 4])
            p = cutlass.max(p, cutlass.max(maxima[tid + 8], maxima[tid + 12]))
            peaks[block * 4 + tid] = (p << 16).bitcast(Float32)
        row = wid // 4 * 16 + lane % 16
        col = wid % 4 * 16 + lane // 16 * 8
        words = cute.make_rmem_tensor(4, Uint32)
        for j in cutlass.range_constexpr(4):
            words[j] = stage[row * 32 + ((col // 2 + j) ^ ((row % 8) * 4))]
        f, a, b, h = self.encode(words, outer)
        # Same lane exchange and native stores as the staged AdamPack.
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


def direction(look, down):
    """Preserve the NS5 schedule, returning its final rounded scratch tile bank."""
    x = look if down else look.view(-1, 128, 512)
    batch = len(x)
    denom = torch.linalg.vector_norm(
        x.mT if down else x, dim=(-1, -2), keepdim=True
    ).clamp_min_(1e-7)
    src = x.view(torch.int32)
    dst = torch.empty_like(src)
    launch(NormalizeBF16(65536), batch, 1, src, denom)
    gram = SymGram(
        rows=128,
        width=512,
        bf16=True,
        tall=down,
        stages=3,
        k_step=32,
        single_barrier=True,
    )
    poly = SymGram(rows=128, width=128, bf16=True, poly=True, stages=2)
    apply = BF16Apply(down=down, hidden=128, width=512, stages=3, single_barrier=True)
    g = x.new_empty((batch, 128, 64), dtype=torch.int32)
    z = torch.empty_like(g)
    for _ in range(5):
        launch(gram, batch, 1, src, g)
        launch(poly, batch, 1, g, z)
        a, b = (src, z) if down else (z, src)
        launch(apply, batch, 1, a, b, dst)
        src, dst = dst, src
    return src.view(torch.bfloat16)


@torch.no_grad()
def update(arm, rates, *, fused=True, warps=1):
    opt = arm.opt
    nv = isinstance(opt, adam.base.Update)
    grads = arm.values[2:4]
    norm = torch.linalg.vector_norm(
        torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
    )
    clip = (1 / (norm + 1e-6)).clamp(max=1)
    opt.step.add_(1)
    models = []
    for i, (master, g) in enumerate(zip(adam.weights(opt), grads, strict=True)):
        bank = opt.banks[i] if nv else None
        look = torch.empty_like(g)
        launch(
            FullMomentum(), g.numel(), 1, bank.m if nv else opt.first[i], g, clip, look
        )
        d = direction(look, i == 1)
        n = len(d)
        partial = master.new_empty((n, 16))
        launch(MatrixEnergy(warps), n, 1, d, partial)
        if nv and fused:
            pack = RMSPack(g.shape[1], g.shape[2], i == 0, True, bank.pack.panel, True)
            launch(
                pack, g.numel(), 1, master, d, partial, rates, bank.peaks, *bank.layouts
            )
        else:
            model = look if nv else opt.params[i]
            if nv:
                models.append(model)
            peak = bank.peaks if nv else master.new_empty(0)
            launch(RMSPublish(nv), n, 1, master, d, partial, rates, model, peak)
        if nv and not opt.collect:
            launch(
                Finish(), g.numel() // 1024, 1, bank.peaks, bank.outer, bank.violation
            )
    if nv and opt.collect:
        opt.publication.publish()
    if nv and not fused:
        for bank, model in zip(opt.banks, models, strict=True):
            bank.encode(model)
    return norm


def bind(arm, *, fused=True, warps=1):
    opt = arm.opt
    for i, (m, g) in enumerate(zip(adam.weights(opt), arm.values[2:4], strict=True)):
        shape = (32, 512, 128) if i else (32, 256, 512)
        for t, dtype in ((m, torch.float32), (g, torch.bfloat16)):
            if (
                t.shape != shape
                or t.dtype != dtype
                or not t.is_cuda
                or not t.is_contiguous()
                or t.device != opt.step.device
                or t.data_ptr() % 16
            ):
                raise ValueError("Expected aligned E32 H128 D512 bank and gradient")
    rates = opt.rates.new_tensor([1 - exact.LR * 0.1, -exact.LR])
    for _ in range(2):
        update(arm, rates, fused=fused, warps=warps)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        norm = update(arm, rates, fused=fused, warps=warps)
    return replace(arm, graphs=(*arm.graphs[:2], graph), norm=norm), rates
