"""Test sharing dead TMA stages with the SiTU gate exchange."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import cutlass
from cutlass import Float32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import situ_eden


class Stripe(situ_eden.Fused):
    @cute.jit
    def gate_column(self, row, col):
        return col ^ ((row & 7) << 2) ^ ((col >> 4) & 3)


class Overlay(situ_eden.Fused):
    def __init__(self, problem, config, mode, route_dot=False):
        super().__init__(problem, config, mode, route_dot)
        if (
            mode != "gate_tma_row"
            or config.tile_k != 128
            or config.stages < 2
            or config.tiles_per_cta != 1
        ):
            raise ValueError("Requires a single gate tile with two full A/B stages")
        self.glu_scratch_elems = 0

    @cute.jit
    def _glu_epilogue(
        self,
        storage,
        acc,
        coords,
        out,
        aux,
        bm,
        bn,
        tidx,
        tma_out,
        tma_out_tensor,
        out_layout,
        work_slot,
    ):
        factors, equalizer, q, s = aux
        factor = factors[0] * factors[1]
        workers = self.config.num_mma_warps * 32
        h = self.problem.n // 2
        if cutlass.const_expr(self.batch_count > 1):
            e = cute.arch.block_idx()[2]
            m = self.problem.m
            equalizer = self._segment(equalizer, e, m)
            q = self._segment(q, e, m * h // 2)
            s = self._segment(s, e, m * h // 16)
        # All consumers have acquired and released the last K tile.
        # This CTA never issues another TMA load into the stage buffers.
        cute.arch.sync_threads()
        layout = cute.make_layout((128, 32), stride=(32, 1))
        a = storage.a.get_tensor(cute.make_layout(32768))
        b = storage.b.get_tensor(cute.make_layout(32768))
        first = cute.make_tensor(cute.recast_ptr(a.iterator, dtype=Float32), layout)
        second = cute.make_tensor(cute.recast_ptr(b.iterator, dtype=Float32), layout)
        if tidx < workers:
            for i in cutlass.range_constexpr(cute.size(acc) // 2):
                row, col = coords[2 * i][0], coords[2 * i][1] // 2
                scale = factor * equalizer[row]
                g, u = acc[2 * i] * scale, acc[2 * i + 1] * scale
                if cutlass.const_expr(self.save_pre):
                    at = (row // 8) * h * 8 + (col // 8) * 64 + row % 8 * 8 + col % 8
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[g, u],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at * 2, word],
                    )
                z, _, _ = self._values(g, u)
                lr = row - bm * 128
                lc = self.gate_column(lr, col % 32)
                if cutlass.const_expr(i < cute.size(acc) // 4):
                    first[lr, lc] = z
                else:
                    second[lr, lc] = z
        cute.arch.sync_threads()
        if tidx < workers:
            for i in cutlass.range_constexpr(16 // self.config.num_mma_warps):
                idx = i * workers + tidx
                r, c = idx % 256 // 2, idx % 2 * 16
                at = (bm * 128 + r) * h + bn * 64 + c
                if cutlass.const_expr(workers == 256):
                    if cutlass.const_expr(i == 0):
                        self._gate_group(first, r, c, q, s, at, h)
                    else:
                        self._gate_group(second, r, c, q, s, at + 32, h)
                else:
                    if tidx < 256:
                        self._gate_group(first, r, c, q, s, at, h)
                    else:
                        self._gate_group(second, r, c, q, s, at + 32, h)


class Registers(situ_eden.Fused):
    """Give a warp two full column groups by permuting the B rows."""

    def __init__(self, problem, config, mode, route_dot=False):
        super().__init__(problem, config, mode, route_dot)
        if mode != "gate_tma_row" or config.num_mma_warps != 16:
            raise ValueError("Requires 8x2 warps")
        self.glu_scratch_elems = 0

    @cute.jit
    def _glu_epilogue(
        self,
        storage,
        acc,
        coords,
        out,
        aux,
        bm,
        bn,
        tidx,
        tma_out,
        tma_out_tensor,
        out_layout,
        work_slot,
    ):
        factors, equalizer, q, s = aux
        factor = factors[0] * factors[1]
        h = self.problem.n // 2
        if cutlass.const_expr(self.batch_count > 1):
            e = cute.arch.block_idx()[2]
            m = self.problem.m
            equalizer = self._segment(equalizer, e, m)
            q = self._segment(q, e, m * h // 2)
            s = self._segment(s, e, m * h // 16)
        if tidx < 512:
            vals = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                row, phys = coords[2 * i][0], coords[2 * i][1] // 2
                col = (phys & ~24) | ((phys & 8) << 1) | ((phys & 16) >> 1)
                scale = factor * equalizer[row]
                g, u = acc[2 * i] * scale, acc[2 * i + 1] * scale
                if cutlass.const_expr(self.save_pre):
                    at = (row // 8) * h * 8 + (col // 8) * 64 + row % 8 * 8 + col % 8
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[g, u],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at * 2, word],
                    )
                z, _, _ = self._values(g, u)
                vals[(i // 8 * 2 + i % 2) * 4 + i // 2 % 4] = z
            # Transpose two group bits with the low lane bits.
            for p in cutlass.range_constexpr(2):
                bit = 1 << p
                for ix in cutlass.range_constexpr(16):
                    if cutlass.const_expr((ix // 4) & bit == 0):
                        v = vals[ix + bit * 4]
                        if (tidx & bit) != 0:
                            v = vals[ix]
                        v = cute.arch.shuffle_sync_bfly(v, bit)
                        if (tidx & bit) != 0:
                            vals[ix] = v
                        else:
                            vals[ix + bit * 4] = v
            r = coords[0][0] + 8 * (tidx % 2)
            c = coords[0][1] // 2
            at = r * h + (c & ~31) + ((c & 8) << 1) + (tidx // 2 % 2) * 32
            self._quant(vals, q, s, at, h)

    _quant = situ_eden.RegisterGate._quant


@contextmanager
def gate_schedule(warps, stages, unroll, overlay):
    cls = situ_eden.Fused
    original = situ_eden.schedule

    def factory(problem, config, mode, route_dot=False):
        if mode == "gate_tma_row" and overlay == "logical":
            return situ_eden.RegisterGate(
                problem, config, "gate_register_row", route_dot
            )
        if mode == "gate_tma_row" and overlay:
            return {
                "stripe": Stripe,
                "register": Registers,
                True: Overlay,
            }[overlay](problem, config, mode, route_dot)
        return cls(problem, config, mode, route_dot)

    def schedule(mode, w):
        if mode == "gate_tma_row":
            return replace(original(mode, warps), stages=stages, k_tile_unroll=unroll)
        return original(mode, w)

    situ_eden.compile_fused.cache_clear()
    try:
        with (
            patch.object(situ_eden, "Fused", factory),
            patch.object(situ_eden, "schedule", schedule),
        ):
            yield
    finally:
        situ_eden.compile_fused.cache_clear()
