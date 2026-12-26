"""Batched symmetric products for the experimental full-width Muon solver."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .._muon_pair import PAIR_FITS
from .expert_gram import _address, _ldmatrix, _mac, _pack, _tile


@cute.jit
def _addr32(panel, row, word, left: cutlass.Constexpr):
    # One 4 KiB panel is either 64x32 (left) or 32x64 (right).
    # Swizzle the complete word index to preserve the half-row bit.
    if cutlass.const_expr(left):
        return panel * 1024 + ((row * 16 + word) ^ ((row & 7) * 4))
    else:
        return panel * 1024 + row * 32 + (word ^ ((row & 7) * 4))


@cute.jit
def _tile32(sm, panel, row, col, trans: cutlass.Constexpr, left: cutlass.Constexpr):
    lane = cute.arch.lane_idx()
    addr = _addr32(panel, row + lane % 16, col // 2 + lane // 16 * 4, left)
    return _ldmatrix(sm, addr, trans)


@cute.jit
def _bf16_mac(a, b0, b1, acc, idx: cutlass.Constexpr):
    acc[idx], acc[idx + 1], acc[idx + 2], acc[idx + 3] = nvvm.inline_ptx_hl(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{ {$w0}, {$w1}, {$w2}, {$w3} }, { {$r0}, {$r1}, {$r2}, {$r3} }, "
        "{ {$r4}, {$r5} }, { {$r6}, {$r7}, {$r8}, {$r9} };",
        write_only_types=[Float32] * 4,
        read_only_args=[*a, b0, b1, acc[idx], acc[idx + 1], acc[idx + 2], acc[idx + 3]],
    )


@cute.jit
def _half_component(word, side: cutlass.Constexpr):
    return Float32(Uint16(word >> (16 * side)).bitcast(Float16))


@cute.jit
def _pair_term(acc, gram, h, diag, stage: cutlass.Constexpr, coeff: cutlass.Constexpr):
    # V is rounded before it enters S. G, H and V are symmetric and
    # stored by a single CTA per triangle tile. W @ S is dense.
    if cutlass.const_expr(stage == "h"):
        result = acc + coeff[0] * gram + coeff[1] * diag
    elif cutlass.const_expr(stage == "v"):
        result = acc + coeff[2] * h + coeff[3] * gram + coeff[4] * diag
    elif cutlass.const_expr(stage == "s"):
        result = (
            Float32(Float16(acc)) + coeff[5] * h + coeff[6] * gram + coeff[7] * diag
        )
    elif cutlass.const_expr(stage == "w"):
        result = acc + coeff[8] * h + coeff[9] * gram + coeff[10] * diag
    else:
        result = coeff[11] * acc + coeff[12] * gram + coeff[13] * diag
    return result


@dataclass(frozen=True)
class SymGram:
    """One CTA per 64x64 tile of an independent matrix.

    The default reads X and forms X X.T, or X.T X for physical down.
    The symmetric polynomial uses G G.T only for a freshly formed G.
    Dense products read a second operand even on diagonal tiles. Only
    the optional approximate Q path mirrors off-diagonal blocks.
    """

    width: int = 768
    tall: bool = False
    stages: int = 2
    warps: int = 4
    poly: bool = False
    bf16: bool = False
    diagonal: bool = False
    dense: bool = False
    k_step: int = 64

    single_barrier: bool = False
    pair_stage: str = ""
    fit: str = "current"
    mirror: bool = False
    upper: bool = False
    rows: int = 256

    def __post_init__(self):
        if self.rows not in (64, 128, 256, 512, 768, 1024) or (
            self.rows != 256 and (not self.bf16 or self.dense)
        ):
            raise ValueError("Unsupported row count or symmetric product type")
        if self.fit not in PAIR_FITS or (self.fit != "current" and not self.pair_stage):
            raise ValueError("Expected a known FP16 pair fit")
        if (self.mirror and self.pair_stage != "q") or (self.upper and not self.mirror):
            raise ValueError("Only the FP16 Q stage supports triangular approximation")
        if self.pair_stage and (
            self.pair_stage not in ("gram", "h", "v", "w", "q")
            or self.bf16
            or self.poly
            or self.diagonal
            or self.dense != (self.pair_stage == "q")
            or self.width != (768 if self.pair_stage == "gram" else 256)
            or (self.tall and self.pair_stage != "gram")
        ):
            raise ValueError("Invalid FP16 pair stage")
        if self.single_barrier and self.stages < 3:
            raise ValueError("Overlapped copies require at least three stages")
        if (
            self.width <= 0
            or self.width % 64
            or self.stages not in (2, 3, 4)
            or self.warps not in (2, 4)
        ):
            raise ValueError("Expected K multiple of 64, 2-4 stages and 2/4 warps")
        if (self.poly or self.dense) and (self.tall or self.width != self.rows):
            raise ValueError("Square products require a square row-major operand")

        if self.k_step not in (32, 64) or (
            self.k_step == 32
            and (
                self.dense or self.poly or (not self.bf16 and self.pair_stage != "gram")
            )
        ):
            raise ValueError("K32 is supported only for the fresh BF16 or paired Gram")
        if self.diagonal and (not self.poly or self.bf16):
            raise ValueError("Only add a diagonal to FP16 segment transforms")

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(
            x,
            args[1] if cutlass.const_expr(self.dense) else x,
            args[0],
            args[2:] if cutlass.const_expr(self.dense) else args[1:],
        ).launch(
            grid=(
                16
                if cutlass.const_expr(self.dense and not self.mirror)
                else (self.rows // 64) * (self.rows // 64 + 1) // 2,
                n,
                1,
            ),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load(self, sm, x, start, tile, k, slot, rhs: cutlass.Constexpr):
        t = cute.arch.thread_idx()[0]
        for i in cutlass.range_constexpr(self.k_step // (4 * self.warps)):
            vec = i * (32 * self.warps) + t
            row, col = vec // 8, vec % 8 * 4
            if cutlass.const_expr(self.k_step == 32 and not self.tall):
                row, col = vec // 4, vec % 4 * 4
            offset = (
                (tile * 64 + row) * (self.width // 2) + k * (self.k_step // 2) + col
            )
            if cutlass.const_expr(self.tall or (rhs and self.dense)):
                offset = (k * self.k_step + row) * (self.rows // 2) + tile * 32 + col
            addr = _address(slot, row, col)
            if cutlass.const_expr(self.k_step == 32):
                addr = _addr32(slot, row, col, not self.tall)
            nvvm.inline_ptx_hl(
                "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
                read_only_args=[
                    (sm.iterator + addr).toint(),
                    x.iterator + start + offset,
                ],
            )

    @cute.jit
    def _fragment(self, sm, slot, row, col, trans: cutlass.Constexpr):
        if cutlass.const_expr(self.k_step == 32):
            return _tile32(sm, slot, row, col, trans, not self.tall)
        else:
            return _tile(sm, slot, row, col, trans)

    @cute.jit
    def _panel(self, sm, slot, row, col, acc, step):
        for k in cutlass.range_constexpr(0, self.k_step, 16):
            a = cute.make_rmem_tensor((2, 4), Uint32)
            for i in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.tall):
                    a[i, 0], a[i, 2], a[i, 1], a[i, 3] = self._fragment(
                        sm, slot, k, row + i * 16, True
                    )
                else:
                    a[i, 0], a[i, 1], a[i, 2], a[i, 3] = self._fragment(
                        sm, slot, row + i * 16, k, False
                    )
            for j in cutlass.range_constexpr(8 // self.warps):
                if cutlass.const_expr(self.tall or self.dense):
                    b0, b1, b2, b3 = self._fragment(
                        sm, slot + step, k, col + j * 16, True
                    )
                else:
                    b0, b2, b1, b3 = self._fragment(
                        sm, slot + step, col + j * 16, k, False
                    )
                for i in cutlass.range_constexpr(2):
                    frag = (a[i, 0], a[i, 1], a[i, 2], a[i, 3])
                    for h in cutlass.range_constexpr(2):
                        idx = (i * (8 // self.warps) + j) * 8 + h * 4
                        b = (b0, b1, b2, b3)
                        if cutlass.const_expr(self.bf16):
                            _bf16_mac(frag, b[h * 2], b[h * 2 + 1], acc, idx)
                        else:
                            _mac(frag, b[h * 2], b[h * 2 + 1], acc, idx)

    @cute.kernel
    def kernel(self, x, y, out, extra):
        tile, batch, _ = cute.arch.block_idx()
        # Packed lower triangle in column groups of length 4, 3, 2, 1.
        c = Int32(tile >= 4) + Int32(tile >= 7) + Int32(tile >= 9)
        r = tile - c * (7 - c) // 2
        if cutlass.const_expr(self.rows == 128):
            # (0,0), (1,0), (1,1). Reuse the diagonal panel.
            r, c = Int32(tile != 0), Int32(tile == 2)
        elif cutlass.const_expr(self.rows != 256):
            # Column j starts after j*tiles - j*(j-1)/2 lower tiles.
            tiles = cutlass.const_expr(self.rows // 64)
            c = Int32(0)
            for j in cutlass.range_constexpr(1, tiles):
                c += Int32(tile >= j * tiles - j * (j - 1) // 2)
            r = tile - c * (2 * tiles - 1 - c) // 2
        elif cutlass.const_expr(self.dense and not self.mirror):
            r, c = tile // 4, tile % 4
        elif cutlass.const_expr(self.upper):
            r, c = c, r
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        row = warp // (self.warps // 2) * 32
        col = warp % (self.warps // 2) * (128 // self.warps)
        stride = cutlass.const_expr(self.rows // 2)
        start = batch * stride * self.width
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout(64 * self.k_step * self.stages), byte_alignment=128
        )
        acc = cute.make_rmem_tensor(128 // self.warps, Float32)
        acc.fill(0.0)
        residual = cute.make_rmem_tensor(64 // self.warps, Uint32)
        residual.fill(0)
        # Each stage holds two swizzled 64x64 panels. Diagonal CTAs on
        # symmetric products reuse one panel for both MMA inputs.
        rhs_offset = Int32(r != c) if cutlass.const_expr(not self.dense) else 1
        for t in cutlass.range_constexpr(self.width // self.k_step + self.stages - 1):
            # With a spare panel, the barrier before issuing a new copy
            # protects both the current read and the previous panel's reuse.
            if cutlass.const_expr(self.single_barrier and t >= self.stages - 1):
                cute.arch.cp_async_wait_group(self.stages - 2)
                cute.arch.sync_threads()
            if cutlass.const_expr(t < self.width // self.k_step):
                self._load(sm, x, start, r, t, 2 * (t % self.stages), False)
                if cutlass.const_expr(not self.dense):
                    if r != c:
                        self._load(sm, y, start, c, t, 2 * (t % self.stages) + 1, True)
                else:
                    self._load(sm, y, start, c, t, 2 * (t % self.stages) + 1, True)
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(t >= self.stages - 1):
                if cutlass.const_expr(not self.single_barrier):
                    cute.arch.cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                # When K reaches this output column, G[row, col] is
                # already in the left panel. Keep it for the polynomial.
                if cutlass.const_expr(self.poly):  # noqa: SIM102
                    if c == t - self.stages + 1:
                        for i in cutlass.range_constexpr(2):
                            for j in cutlass.range_constexpr(8 // self.warps):
                                ind = (i * (8 // self.warps) + j) * 4
                                (
                                    residual[ind],
                                    residual[ind + 1],
                                    residual[ind + 2],
                                    residual[ind + 3],
                                ) = _tile(
                                    sm,
                                    2 * ((t + 1) % self.stages),
                                    row + i * 16,
                                    col + j * 16,
                                    False,
                                )
                self._panel(sm, 2 * ((t + 1) % self.stages), row, col, acc, rhs_offset)
                if cutlass.const_expr(
                    not self.single_barrier
                    and t + 1 < self.width // self.k_step + self.stages - 1
                ):
                    cute.arch.sync_threads()
        for p in cutlass.range_constexpr(64 // self.warps):
            u = r * 64 + row + p // (32 // self.warps) * 16 + p % 2 * 8
            v = c * 64 + col + p // 2 % (16 // self.warps) * 8
            off = (
                batch * (self.rows * stride)
                + (u + lane // 4) * stride
                + v // 2
                + lane % 4
            )
            lo, hi = acc[2 * p], acc[2 * p + 1]
            if cutlass.const_expr(self.poly):
                old = residual[p]
                if cutlass.const_expr(self.bf16):
                    left = Float32(Uint16(old).bitcast(BFloat16))
                    right = Float32(Uint16(old >> 16).bitcast(BFloat16))
                else:
                    left = Float32(Uint16(old).bitcast(Float16))
                    right = Float32(Uint16(old >> 16).bitcast(Float16))
                lo = 2.0315 * lo - 4.775 * left
                hi = 2.0315 * hi - 4.775 * right
                # Preserve Lt rounding before the separate diagonal addition.
                if cutlass.const_expr(self.diagonal):  # noqa: SIM102
                    if (u == v) & (lane // 8 == lane % 4):
                        lo = Float32(Float16(lo)) + 3.4445 * Float32(lane // 4 % 2 == 0)
                        hi = Float32(Float16(hi)) + 3.4445 * Float32(lane // 4 % 2 == 1)
            if cutlass.const_expr(self.pair_stage in ("h", "v", "w", "q")):
                coeff = PAIR_FITS[self.fit]
                gword = Uint32(0)
                if cutlass.const_expr(self.pair_stage == "h"):
                    gword = Uint32(x[off])
                elif cutlass.const_expr(
                    self.pair_stage == "v"
                    or (self.pair_stage == "w" and self.fit != "diagonal")
                    or (self.pair_stage == "q" and self.fit != "no_q_gram")
                ):
                    gword = Uint32(extra[0][off])
                hword = Uint32(0)
                if cutlass.const_expr(self.pair_stage == "v"):
                    hword = Uint32(x[off])
                elif cutlass.const_expr(
                    self.pair_stage == "w" and self.fit == "current"
                ):
                    hword = Uint32(extra[1][off])
                g0, g1 = _half_component(gword, 0), _half_component(gword, 1)
                h0, h1 = _half_component(hword, 0), _half_component(hword, 1)
                delta = u + lane // 4 - v - (lane % 4) * 2
                d0, d1 = Float32(delta == 0), Float32(delta == 1)
                lo = _pair_term(lo, g0, h0, d0, self.pair_stage, coeff)
                hi = _pair_term(hi, g1, h1, d1, self.pair_stage, coeff)
                if cutlass.const_expr(self.pair_stage == "v"):
                    s = _pack(
                        _pair_term(lo, g0, h0, d0, "s", coeff),
                        _pair_term(hi, g1, h1, d1, "s", coeff),
                    )
                    extra[1][off] = s
                    if r != c:
                        extra[1][
                            batch * (self.rows * stride)
                            + (v + lane // 4) * stride
                            + u // 2
                            + lane % 4
                        ] = cute.arch.movmatrix_trans(s)
            if cutlass.const_expr(self.bf16):
                word = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Uint32],
                    read_only_args=[hi, lo],
                )
            else:
                word = _pack(lo, hi)
            out[off] = word
            if cutlass.const_expr(not self.dense or self.mirror):  # noqa: SIM102
                if r != c:
                    out[
                        batch * (self.rows * stride)
                        + (v + lane // 4) * stride
                        + u // 2
                        + lane % 4
                    ] = cute.arch.movmatrix_trans(word)
