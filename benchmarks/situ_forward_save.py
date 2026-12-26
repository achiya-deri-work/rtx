"""H128 study. Prepare gate/up dW from original BF16 token rows.

CTA owns 64 expert slots x 64 channels. Lane t reads 16 BF16 at
(slot=t//4, channel=16*(t%4)). Stage equalized rows in 16 KiB of
shared FP32, synchronize once, then read (slot=16*(t%4), channel=t//4)
vertically for dW. The XOR swizzle separates each quarter of 64 rows.
No second writer. A 128-aligned capacity keeps all tiles expert local.
"""

from dataclasses import dataclass, replace

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import (
    _alloc,
    _backward_mm,
    _check_buffers,
    _gradient_peaks,
    _mm,
)
from rtx.experimental_situ_moe import (
    _hidden_down,
    _layout,
    _overlap_square,
    _panel_project,
    _reduce,
)
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare
from rtx.kernels.situ_overlap import ScatterOverlap

from .eden_forward_save import RoundBoth, SaveBoth


@dataclass(frozen=True)
class Columns(SaveBoth):
    width: int
    capacity: int
    rows: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * self.width // 4096, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(4096)
        )
        self.tile64(
            x, args, cute.arch.block_idx()[0], cute.arch.thread_idx()[0], scratch, 0
        )

    @cute.jit
    def tile64(self, x, args, block, tid, scratch, offset):
        ids, eq, fx, q, s = args[:5]
        k = self.width
        c = self.capacity
        row0 = block // (k // 64) * 64
        col0 = block % (k // 64) * 64
        row = tid // 4
        col = tid % 4 * 16
        slot = row0 + row
        # Balanced assignments. An invalid ID never addresses the input.
        raw = ids[slot]
        token = Int32(0)
        if (raw >= 0) & (raw < x.shape[0] // k):
            token = Int32(raw)
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + token * k + col0 + col],
        )
        r = eq[token]
        if cutlass.const_expr(self.rows):  # noqa: SIM102
            if (col0 == 0) & (col == 0):
                args[7][slot] = r
                args[8][slot] = token
        t = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(8):
            a = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            b = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
            if cutlass.const_expr(self.cheap):
                # One reciprocal per row fragment. The forward copy below
                # always uses the original division, including its rounding.
                t[2 * j] = a * (Float32(1) / r)
                t[2 * j + 1] = b * (Float32(1) / r)
            else:
                t[2 * j], t[2 * j + 1] = a / r, b / r
        mask = (row % 8) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
        for j in cutlass.range_constexpr(16):
            scratch[offset + row * 64 + ((col + j) ^ mask)] = t[j]
        if cutlass.const_expr(self.rows):
            if cutlass.const_expr(self.cheap):
                for j in cutlass.range_constexpr(8):
                    t[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32) / r
                    t[2 * j + 1] = (
                        Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32) / r
                    )
            self.encode(t, args[5], args[6], slot * k + col0 + col, k, fx[0], False)
        cute.arch.sync_threads()
        col = tid // 4
        row = tid % 4 * 16
        for j in cutlass.range_constexpr(16):
            mask = ((row + j) % 8) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
            t[j] = scratch[offset + (row + j) * 64 + (col ^ mask)]
        at = ((row0 // c) * k + col0 + col) * c + row0 % c + row
        if cutlass.const_expr(self.cheap):
            peak = Int32(0)
            for j in cutlass.range_constexpr(16):
                peak = cutlass.max(peak, t[j].bitcast(Int32) & 0x7FFFFFFF)
            scale = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * fx[0]))
            inv = Float32(1) / (scale.to(Float32) * fx[0])
            pair = cute.make_rmem_tensor(2, Int32)
            for j in cutlass.range_constexpr(2):
                word = Int32(0)
                for z in cutlass.range_constexpr(4):
                    v = 8 * j + 2 * z
                    code = Int32(self._quantize_pair(t[v] * inv, t[v + 1] * inv))
                    word |= code << (8 * z)
                pair[j] = word
            nvvm.inline_ptx_hl(
                "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[q.iterator + at // 2, pair[0], pair[1]],
            )
            s[self.scale_offset(at, c)] = scale.bitcast(Uint8)
        else:
            self.encode(t, q, s, at, c, fx[0], True)


@torch.library.custom_op(
    "rtx_study::situ_columns", mutates_args=(), device_types="cuda"
)
def columns(
    x: torch.Tensor,
    ids: torch.Tensor,
    eq: torch.Tensor,
    fx: torch.Tensor,
    rows: bool,
    cheap: bool,
) -> list[torch.Tensor]:
    from rtx.fp4 import _check_sm12x

    _check_sm12x(x.device)
    n, d = x.shape
    e, c = ids.shape
    if min(e, n, d, c) <= 0 or c % 128 or d % 256 or max(n, e * c) * d >= 2**31:
        raise ValueError("Expected full H128 tiles")
    _check_buffers(
        x.device,
        [x, ids, eq, fx],
        [
            (x.shape, torch.bfloat16),
            (ids.shape, torch.int64),
            ((n,), torch.float32),
            ((1,), torch.float32),
        ],
    )
    out = fake_columns(x, ids, eq, fx, rows, cheap)
    launch(
        Columns(False, False, cheap, d, c, rows),
        e * c,
        d,
        x if x.data_ptr() % 32 == 0 else x.clone(),
        ids,
        eq,
        fx,
        *out,
    )
    return out


@columns.register_fake
def fake_columns(x, ids, eq, fx, rows, cheap):
    e, c = ids.shape
    d = x.shape[1]
    out = list(_alloc(x, e * d, c))
    if rows:
        out.extend(
            (
                *_alloc(x, e * c, d),
                eq.new_empty(e * c),
                ids.new_empty(e * c, dtype=torch.int32),
            )
        )
    return out


@dataclass(frozen=True)
class GateRound(RoundBoth):
    @cute.kernel
    def kernel(self, x, args):
        w, mx, mw, ux, uw, sx, sw, fx, fw, fg, fa = args
        block = cute.arch.block_idx()[0]
        if block < self.op.extra:
            self.emit(x, mx, ux, sx, fx, block, fg[0], False)
        else:
            self.emit(w, mw, uw, sw, fw, block - self.op.extra, fa[0], True)


@torch.library.custom_op(
    "rtx_study::situ_gate_round", mutates_args=(), device_types="cuda"
)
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
) -> list[torch.Tensor]:
    from rtx.experimental_situ_eden import _aligned

    for t in (tx, tw):
        _aligned(t.shape[0], t.shape[1] * 16)
    if (
        tx.numel() != tw.numel()
        or (tx.data_ptr() | tw.data_ptr()) % 8
        or (ux.data_ptr() | uw.data_ptr()) % 16
    ):
        raise ValueError("Unaligned rounding buffers")
    _check_buffers(
        tx.device,
        [tx, tw, peaks, ux, uw, fg, fa],
        [
            (tx.shape, torch.bfloat16),
            (tw.shape, torch.bfloat16),
            ((2,), torch.float32),
            ((tx.numel(),), torch.float32),
            ((tw.numel(),), torch.float32),
            ((1,), torch.float32),
            ((1,), torch.float32),
        ],
    )
    out = fake_finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap)
    op = GateRound(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    if extra:
        x, ids, eq = extra
        n, d = x.shape
        e, c = ids.shape
        if (
            min(n, d, e, c) <= 0
            or c % 128
            or d % 256
            or max(n, e * c) * d >= 2**31
            or tx.shape[0] != e * c
        ):
            raise ValueError("Expected balanced X")
        _check_buffers(
            tx.device,
            extra,
            [
                (x.shape, torch.bfloat16),
                (ids.shape, torch.int64),
                ((n,), torch.float32),
            ],
        )
        launch(
            Late(False, False, cheap, d, c, False, op),
            e * c,
            d,
            x if x.data_ptr() % 32 == 0 else x.clone(),
            ids,
            eq,
            fa,
            *out[4:],
            tx,
            tw,
            *peaks.split(1),
            ux,
            uw,
            *out[:4],
            fg,
        )
    else:
        launch(op, *tx.shape, tx, tw, *peaks.split(1), ux, uw, *out, fg, fa)
    return out


@finish.register_fake
def fake_finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap):
    out = [
        tx.new_empty(tx.shape, dtype=torch.float8_e4m3fn),
        tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn),
        peaks.new_empty(2),
        peaks.new_empty(2),
    ]

    if extra:
        x, ids, _ = extra
        out.extend(_alloc(x, ids.shape[0] * x.shape[1], ids.shape[1]))
    return out


@dataclass(frozen=True)
class Mixed(ScatterOverlap):
    col: Columns

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        g, d, r, f, p = args[:5]
        self.scan(x, g, d, r, p).launch(
            grid=(self.first_count // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(p, f, True).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
        self.emit(x, args, m).launch(
            grid=(
                self.second_count * self.chunk // 4096
                + self.tokens * self.peaks.k // 4096
                + self.tokens * self.scatter.routes * self.peaks.k // 8192,
                1,
                1,
            ),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def emit(self, x, args, m: Int32):
        block = cute.arch.block_idx()[0]
        count = self.tokens * self.peaks.k // 4096
        primary = self.second_count * self.chunk // 4096 + count
        total = primary + self.tokens * self.scatter.routes * self.peaks.k // 8192
        i, j = self.partition(block, primary, total)
        if i == j:
            # Two independent 64x64 tiles per CTA share one barrier.
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(8192)
            )
            tid = cute.arch.thread_idx()[0]
            self.col.tile64(
                x,
                (args[20], args[2], args[3], args[21], args[22]),
                (block - i) * 2 + tid // 256,
                tid % 256,
                scratch,
                (tid // 256) * 4096,
            )
        else:
            a, b = self.partition(i, count, primary)
            if a != b:
                self.scatter.scatter_warp(
                    x,
                    (args[3], args[2], *args[15:20]),
                    m,
                    a * 16 + cute.arch.warp_idx(),
                )
            elif cutlass.const_expr(self.first_gate):
                self.down.pack_block(args[1], args[10:15], i - a)
            else:
                self.gate.pack_block(args[0], args[5:10], i - a)


@torch.library.custom_op(
    "rtx_study::situ_mix_columns", mutates_args=(), device_types="cuda"
)
def mixed(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    ids: torch.Tensor,
    inv: torch.Tensor,
    dx: int,
    panel: int,
    first: bool,
    compiled: bool,
    streaming: bool,
    cheap: bool,
) -> list[torch.Tensor]:
    from rtx.fp4 import _check_sm12x
    from rtx.kernels.situ_eden_peaks import Peaks
    from rtx.kernels.situ_grouped_scatter import WarpScatter
    from rtx.kernels.situ_square_weights import SquareWeights, StreamingSquareWeights

    _check_sm12x(x.device)
    n, d, e, c, k, cs = _layout(ids, inv, x.shape[1])
    if not (
        n % 128 == 0
        and d % 256 == 0
        and c == cs
        and e * c == n * k
        and k <= 8
        and e * d * 256 < 2**31
        and all(
            not t or (t >= 128 and t % 128 == 0 and d % t == 0) for t in (dx, panel)
        )
    ):
        raise ValueError("Expected balanced H128 expert tiles")
    _check_buffers(
        x.device,
        [x, g, w],
        [
            ((n, d), torch.bfloat16),
            ((e, 256, d), torch.bfloat16),
            ((e, d, 128), torch.bfloat16),
        ],
    )
    out = fake_mixed(x, g, w, ids, inv, dx, panel, first, compiled, streaming, cheap)
    r, f = out[:2]
    cls = StreamingSquareWeights if streaming else SquareWeights
    op = Mixed(
        cls(256, d, True, True, dx),
        cls(d, 128, False, True, panel),
        Peaks(d, 128, e * d, 0.5, compiled, True, e, False),
        n,
        first,
        True,
        2048,
        WarpScatter(d, k),
        Columns(False, False, cheap, d, c, False),
    )
    x, g, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, g, w))
    launch(
        op,
        n,
        d,
        x,
        g,
        w,
        r,
        f,
        f.new_empty(op.first_count),
        f[1:2],
        *out[2:6],
        f[3:],
        *out[6:10],
        inv,
        *out[10:14],
        ids,
        *out[14:],
    )
    return out


@mixed.register_fake
def fake_mixed(x, g, w, ids, inv, dx, panel, first, compiled, streaming, cheap):
    from rtx.experimental_situ_moe import _overlap_square_fake

    return [
        *_overlap_square_fake(
            x, g, w, dx, panel, first, True, 2048, compiled, inverse=inv
        ),
        *_alloc(x, ids.shape[0] * x.shape[1], ids.shape[1]),
    ]


@dataclass(frozen=True)
class Late(Columns):
    rounding: GateRound

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        n = self.rounding.op.extra + self.rounding.second.extra
        self.mix(x, args).launch(
            grid=(m * self.width // 4096 + n, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def mix(self, x, args):
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        n = self.rounding.op.extra + self.rounding.second.extra
        if block < n:
            tx, tw, mx, mw, ux, uw, sx, sw, fx, fw, fg = args[5:]
            if tid < 128:
                if block < self.rounding.op.extra:
                    self.rounding.emit(tx, mx, ux, sx, fx, block, fg[0], False)
                else:
                    self.rounding.emit(
                        tw,
                        mw,
                        uw,
                        sw,
                        fw,
                        block - self.rounding.op.extra,
                        args[2][0],
                        True,
                    )
        else:
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(4096)
            )
            self.tile64(x, args[:5], block - n, tid, scratch, 0)


class Study(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, weights, ids, inverse, plan, dx_panel, when, cheap):
        e, _c = ids.shape
        both = when == "both"
        ctx.plan, ctx.dx_panel, ctx.when, ctx.cheap = plan, dx_panel, when, cheap
        panel = plan.down_panel
        if when == "mixed":
            buf = mixed(
                x,
                g,
                w,
                ids,
                inverse,
                dx_panel,
                panel,
                plan.overlap_scan.startswith("gate"),
                torch.compiler.is_compiling(),
                plan.overlap_scan.endswith("_stream"),
                cheap,
            )
        else:
            buf = _overlap_square(
                x,
                g,
                w,
                dx_panel,
                panel,
                plan.overlap_scan.startswith("gate"),
                True,
                2048,
                torch.compiler.is_compiling(),
                False,
                True,
                plan.overlap_scan.endswith("_stream"),
                None if both else inverse,
            )
        eq, f, gq, gs, gt, gst, wq, ws, wt, wst = buf[:10]
        fx, _fg, _fz, _fd = f.split(1)
        if both:
            xt, xa, aq, sa, r, index = columns(x, ids, eq, fx, True, cheap)
        else:
            aq, sa, r, index = buf[10:14]
            if when == "mixed":
                xt, xa = buf[14:]
            if when in ("late", "joined"):
                xt, xa = x, eq
            elif when == "early":
                xt, xa = columns(x, ids, eq, fx, False, cheap)
        pre, q, s = _mm(
            (aq, sa),
            (gq, gs),
            plan.gate_warps,
            "gate_" + plan.gate_path + "_row",
            r,
            experts=e,
            factors=f[:2],
        )
        if when == "after":
            xt, xa = columns(x, ids, eq, fx, False, cheap)
        if panel:
            out = _panel_project(
                q,
                wq,
                s,
                ws,
                f[2:],
                ids,
                weights,
                inverse,
                panel,
                plan.down_k128,
                True,
                plan.wide_down,
            )
        else:
            slots = _mm(
                (q, s),
                (wq, ws),
                plan.gate_warps,
                k128=plan.down_k128,
                experts=e,
                factors=f[2:],
            )[0]
            out = _reduce(slots, ids, weights, inverse, True)
        ctx.save_for_backward(
            xt, xa, f, r, index, gt, gst, wt, wst, pre, q, s, ids, weights, inverse
        )
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        xt, xa, f, r, index, gt, gst, wt, wst, pre, q, s, ids, weights, inverse = (
            ctx.saved_tensors
        )
        fx, fg, fz, fd = f.split(1)
        e, _c = ids.shape
        plan = ctx.plan
        dd, dr, buffers, ux, uw, sx, sw = _hidden_down(
            dy.contiguous(),
            index,
            weights,
            (wt, wst, fd),
            (q, s, fz),
            r,
            pre,
            plan,
            True,
            True,
            True,
            True,
            inverse,
        )
        qx, tx, qw, tw = buffers
        peaks = _gradient_peaks(tx, tw)
        if ctx.when == "late":
            xt, xa = columns(xt, ids, xa, fx, False, ctx.cheap)
        if ctx.when == "joined":
            ax, aw, ox, ow, xt, xa = finish(
                tx, tw, peaks, ux, uw, fg, fx, [xt, ids, xa], ctx.cheap
            )
        else:
            ax, aw, ox, ow = finish(tx, tw, peaks, ux, uw, fg, fx, [], False)
        panel = ctx.dx_panel
        dx = _backward_mm(
            (qx, tx),
            (gt, gst, fg),
            sx,
            "partner_z_gu",
            ux,
            plan,
            plan.gu_tile,
            "row_restore",
            r,
            experts=e,
            prepared=(gt, gst, ax, ox),
            panel=panel,
            route=(ids, weights, inverse) if panel else None,
        )[0]
        dg = _backward_mm(
            (qw, tw),
            (xt, xa, fx),
            sw,
            "partner_z",
            uw,
            plan,
            plan.x_tile,
            "plain",
            experts=e,
            prepared=(xt, xa, aw, ow),
        )[0]
        if not panel:
            dx = _reduce(dx, ids, weights, inverse, False)
        return (
            dx,
            dg.view(e, 256, -1),
            dd.view(e, -1, 128),
            dr,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def study(x, g, w, route, cfg, when, cheap=False):
    ids, weights, inv = route
    n, d, e, c, k, cs = _layout(ids, inv, x.shape[1])
    if (
        when not in ("early", "after", "both", "late", "mixed", "joined")
        or not cfg.joint_scatter
        or cfg.adjoint != "paired_stream"
        or not cfg.scatter_dy
        or cfg.dx_panel is None
        or n % 128
        or c != cs
        or e * c != n * k
        or x.shape[0] != n
        or weights.shape != ids.shape
        or g.shape != (e, 256, d)
        or w.shape != (e, d, 128)
    ):
        raise ValueError("Full balanced H128 training study only")
    plan = replace(
        cfg.plan(rotation_size=16, square_weights=True), paired_mode="paired_direct"
    )
    return Study.apply(x, g, w, weights, ids, inv, plan, cfg.dx_panel, when, cheap)
