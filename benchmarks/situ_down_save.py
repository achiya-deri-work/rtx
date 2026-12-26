"""E32 study of a direct down dW operand from saved SiTU preactivations."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import (
    _alloc,
    _check_buffers,
    _gradient_peaks,
    _mm,
    _product,
)
from rtx.experimental_situ_moe import _hidden_down, _reduce, _reuse_pack, _scatter_dy
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_mlp import NVFP4SiTUKernel
from rtx.kernels.situ_eden import prepare
from rtx.kernels.situ_eden_adjoint import CorrectedDerivative, offset
from rtx.kernels.situ_eden_peaks import GradientPeaks, _block_max
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_partner_tile import PartnerTile
from rtx.kernels.situ_token_tile import TokenTile

from .eden_forward_save import RoundBoth, SaveBoth
from .situ_forward_save import finish
from .situ_one_pass import Mixed, Stream, fake, pack


@dataclass(frozen=True)
class Weighted(SaveBoth):
    """One 64x64 tile, BF16 pairs stored in 8x8 blocks, one CTA barrier."""

    capacity: int
    _tanh = NVFP4SiTUKernel._tanh
    _values = CorrectedDerivative._values

    @cute.jit
    def __call__(self, pre, args, m: Int32, h: Int32, stream):
        self.kernel(pre, args).launch(
            grid=(m // 32, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, pre, args):
        self.tile(pre, args, cute.arch.block_idx()[0])

    @cute.jit
    def tile(self, pre, args, block):
        weight, q, s = args
        tid = cute.arch.thread_idx()[0]
        row0 = block // 2 * 64
        col0 = block % 2 * 64
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(4096)
        )
        # Read both halves of two adjacent 8-column slabs. The 8x8
        # preactivation layout puts consecutive threads on contiguous pairs.
        row = tid // 64 * 16 + tid % 8
        col = tid // 8 % 8 * 8
        for step in cutlass.range_constexpr(2):
            r = row + step * 8
            at = offset(row0 + r, col0 + col, 128)
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[pre.iterator + at * 2],
            )
            factor = weight[row0 + r]
            mask = r % 8 ^ ((col // 32) * 8) ^ ((r // 16) * 8)
            for j in cutlass.range_constexpr(8):
                g = Uint16(words[j]).bitcast(BFloat16).to(Float32)
                u = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                z, _, _ = self._values(g, u)
                scratch[r * 64 + ((col + j) ^ mask)] = z * factor
        cute.arch.sync_threads()
        t = cute.make_rmem_tensor(16, Float32)
        c = tid // 4
        r = tid % 4 * 16
        for j in cutlass.range_constexpr(16):
            mask = (r + j) % 8 ^ ((c // 32) * 8) ^ ((r // 16) * 8)
            t[j] = scratch[(r + j) * 64 + (c ^ mask)]
        k = self.capacity
        dest = (row0 // k * 128 + col0 + c) * k + row0 % k + r
        self.encode(t, q, s, dest, k, Float32(1 / 16), True)


@torch.library.custom_op(
    "rtx_study::weighted_situ", mutates_args=(), device_types="cuda"
)
def weighted(
    pre: torch.Tensor, weights: torch.Tensor, cheap: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    e, c = weights.shape
    m = e * c
    if min(e, c) <= 0 or c % 128 or m * 256 >= 2**31 or pre.data_ptr() % 32:
        raise ValueError("Expected full aligned H128 SiTU slots")
    _check_buffers(
        pre.device,
        [pre, weights],
        [((m, 256), torch.bfloat16), ((e, c), torch.float32)],
    )
    out = fake_weighted(pre, weights, cheap)
    launch(Weighted(False, False, cheap, c), m, 128, pre, weights, *out)
    return out


@weighted.register_fake
def fake_weighted(pre, weights, cheap):
    return _alloc(pre, weights.shape[0] * 128, weights.shape[1])


@dataclass(frozen=True)
class Direct(TokenTile):
    # The sign input is the unit equalizer. Skip the corresponding butterfly.
    @cute.jit
    def wide_rotate(self, values, signs, presigned: cutlass.Constexpr = False):
        pass


@dataclass(frozen=True)
class Unequal(GradientPeaks):
    @cute.jit
    def __call__(self, x, args, rows: Int32, cols: Int32, stream):
        w, partial, out = args
        self.scan(x, w, partial, rows).launch(
            grid=((rows + cols) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.reduce(partial, out, rows, cols).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def reduce(self, partial, out, rows: Int32, cols: Int32):
        idx = cute.arch.block_idx()[0]
        lo, hi = Int32(0), rows
        if idx == 1:
            lo, hi = rows, rows + cols
        bits = _block_max(partial, lo, hi)
        if cute.arch.thread_idx()[0] == 0:
            out[idx] = bits.bitcast(Float32)


@dataclass(frozen=True)
class DownRound(RoundBoth):
    routes: int
    scatter_scales = PartnerTile.scatter_scales

    @property
    def grad(self):
        return self.op

    @cute.kernel
    def kernel(self, x, args):
        w, mx, mw, ux, uw, sx, sw, fx, fw, inverse = args
        block = cute.arch.block_idx()[0]
        if block < self.op.extra:
            idx = block * 128 + cute.arch.thread_idx()[0]
            scale = self.op.rounder.tensor_scale(mx)
            if idx == 0:
                fx[0], fx[1] = scale, Float32(1 / 1024)
            self.scatter_scales(x, scale, ux, sx, idx, inverse)
        else:
            self.emit(w, mw, uw, sw, fw, block - self.op.extra, Float32(1 / 16), True)


@torch.library.custom_op(
    "rtx_study::direct_token", mutates_args=(), device_types="cuda"
)
def direct(
    g: torch.Tensor,
    index: torch.Tensor,
    unit: torch.Tensor,
    tx: torch.Tensor,
    inverse: torch.Tensor,
    rx: torch.Tensor,
    rw: torch.Tensor,
    experts: int,
) -> list[torch.Tensor]:
    n, d = g.shape
    m = inverse.numel()
    if (
        n <= 0
        or experts != 32
        or d != 512
        or m != 4 * n
        or m % (128 * experts)
        or m * d >= 2**31
    ):
        raise ValueError("Expected balanced E32 D512 top four")
    _check_buffers(
        g.device,
        [g, index, unit, tx, inverse, rx, rw],
        [
            ((n, d), torch.bfloat16),
            ((m,), torch.int32),
            ((m,), torch.float32),
            ((n, d // 16), torch.bfloat16),
            ((n, 4), torch.int64),
            ((n * d // 16,), torch.float32),
            ((m * d // 16,), torch.float32),
        ],
    )
    if (g.data_ptr() | tx.data_ptr() | rx.data_ptr() | rw.data_ptr()) % 16:
        raise ValueError("Expected aligned gradient buffers")
    q, sx, sw, fx, fw = fake_direct(g, index, unit, tx, inverse, rx, rw, experts)
    tw = sw.new_empty(sw.shape, dtype=torch.bfloat16)
    launch(
        Direct(d, m // experts, 64, 256, wide=g.data_ptr() % 32 == 0),
        m,
        d,
        g,
        unit,
        q,
        tw,
        index,
    )
    rows, cols = tx.numel() // 256, tw.numel() // 256
    peaks = fx.new_empty(2)
    launch(Unequal(), rows, cols, tx, tw, peaks.new_empty(rows + cols), peaks)
    op = DownRound(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw)), 4
    )
    launch(op, n, d, tx, tw, *peaks.split(1), rx, rw, sx, sw, fx, fw, inverse)
    return [q, sx, sw, fx, fw]


@direct.register_fake
def fake_direct(g, index, unit, tx, inverse, rx, rw, experts):
    q, sw = _alloc(g, experts * g.shape[1], index.numel() // experts)
    return [
        q,
        sw.new_empty((index.numel(), tx.shape[1])),
        sw,
        rx.new_empty(2),
        rw.new_empty(2),
    ]


@dataclass(frozen=True)
class Combined(Weighted):
    """Every other CTA prepares columns. Other CTAs reduce eight FP32 rows."""

    @cute.jit
    def __call__(self, pre, args, m: Int32, h: Int32, stream):
        self.mix(pre, args).launch(
            grid=(m // 16, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def mix(self, pre, args):
        b = cute.arch.block_idx()[0]
        if b % 2 == 0:
            self.tile(pre, args[:3], b // 2)
        else:
            w, slots, inv, out = args[0], args[3], args[4], args[5]
            token = b // 2 * 8 + cute.arch.warp_idx()
            lane = cute.arch.lane_idx()
            slot = Int32(-1)
            weight = Float32(0)
            if lane < 4:
                v = inv[token * 4 + lane]
                if (v >= 0) & (v < self.capacity * 32):
                    slot = Int32(v)
                    weight = w[slot]
            for step in cutlass.range_constexpr(2):
                col = step * 256 + lane * 8
                vals = cute.make_rmem_tensor(8, Float32)
                vals.fill(Float32(0))
                for j in cutlass.range_constexpr(4):
                    src = cute.arch.shuffle_sync(slot, j)
                    scale = cute.arch.shuffle_sync(weight, j)
                    if src >= 0:
                        words = nvvm.inline_ptx_hl(
                            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                            write_only_types=[Uint32] * 4,
                            read_only_args=[slots.iterator + src * 512 + col],
                        )
                        for i in cutlass.range_constexpr(4):
                            vals[2 * i] += (
                                Float32(Uint16(words[i]).bitcast(BFloat16)) * scale
                            )
                            vals[2 * i + 1] += (
                                Float32(Uint16(words[i] >> 16).bitcast(BFloat16))
                                * scale
                            )
                for i in cutlass.range_constexpr(2):
                    nvvm.inline_ptx_hl(
                        "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                        read_only_args=[
                            out.iterator + token * 512 + col + i * 4,
                            vals[i * 4],
                            vals[i * 4 + 1],
                            vals[i * 4 + 2],
                            vals[i * 4 + 3],
                        ],
                    )


@torch.library.custom_op(
    "rtx_study::down_combine", mutates_args=(), device_types="cuda"
)
def combine(
    pre: torch.Tensor,
    weight: torch.Tensor,
    slots: torch.Tensor,
    ids: torch.Tensor,
    inv: torch.Tensor,
    cheap: bool,
    fused: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from rtx.experimental_situ_moe import _layout

    n, d, e, c, k, cs = _layout(ids, inv, slots.shape[1])
    if (
        (e, k, d) != (32, 4, 512)
        or c != cs
        or n * 4 != e * c
        or (pre.data_ptr() % 32 or slots.data_ptr() % 16)
    ):
        raise ValueError("Expected aligned E32 D512 inputs")
    _check_buffers(
        pre.device,
        [pre, weight, slots, inv],
        [
            ((e * c, 256), torch.bfloat16),
            ((e, c), torch.float32),
            ((e * c, 512), torch.bfloat16),
            ((n, 4), torch.int64),
        ],
    )
    if not fused:
        q, s = weighted(pre, weight, cheap)
        return _reduce(slots, ids, weight, inv, True), q, s
    y, q, s = fake_combine(pre, weight, slots, ids, inv, cheap, fused)
    launch(
        Combined(False, False, cheap, c), e * c, 128, pre, weight, q, s, slots, inv, y
    )
    return y, q, s


@combine.register_fake
def fake_combine(pre, weight, slots, ids, inv, cheap, fused):
    return weight.new_empty((inv.shape[0], 512)), *fake_weighted(pre, weight, cheap)


@dataclass(frozen=True)
class Third(WarpScatter):
    """One additional clipping candidate for each 16-channel token group."""

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        best = self._e4m3_scale(peak * Float32(128 / 6))
        err, word = self._candidate(values, best.to(Float32) * outer, False)
        for j in cutlass.range_constexpr(2):
            alt = self._e4m3_scale(peak * Float32(32 if j == 0 else 128 / 6.75))
            loss, tmp = self._candidate(values, alt.to(Float32) * outer, False)
            if loss < err:
                best, err, word = alt, loss, tmp
        return word, best.bitcast(cutlass.Uint8)


@torch.library.custom_op("rtx_study::third_input", mutates_args=(), device_types="cuda")
def third_input(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, inv: torch.Tensor
) -> list[torch.Tensor]:
    n, d = x.shape
    if (
        d != 512
        or n <= 0
        or n % 1024
        or n * 4 * d >= 2**31
        or (n // 8 + 1536) * (n // 8) >= 2**31
    ):
        raise ValueError("Expected E32 D512 top four")
    _check_buffers(
        x.device,
        [x, g, w, inv],
        [
            ((n, d), torch.bfloat16),
            ((32, 256, d), torch.bfloat16),
            ((32, d, 128), torch.bfloat16),
            ((n, 4), torch.int64),
        ],
    )
    if (x.data_ptr() | g.data_ptr() | w.data_ptr()) % 16:
        raise ValueError("Unaligned input")
    out = fake_third(x, g, w, inv)
    op = Mixed(
        Stream(256, d, True, True, 0),
        Stream(d, 128, False, True, 0),
        Third(d, 4),
        n,
        512,
        "mixed",
    )
    launch(op, n, d, x, g, w, inv, *out)
    return out


@third_input.register_fake
def fake_third(x, g, w, inv):
    return fake(x, g, w, inv, 0, 0, "mixed", True)


class DownSave(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, weight, ids, inv, plan, tag):
        e, c = ids.shape
        ctx.both = tag in ("both", "third")
        ctx.third = tag == "third"
        if ctx.both:
            tag = "fused6"
        if (
            e != 32
            or c % 128
            or x.shape != (8 * c, 512)
            or weight.shape != ids.shape
            or inv.shape != (8 * c, 4)
            or plan.down_panel
            or tag
            not in ("unit", "early", "late", "early6", "late6", "fused", "fused6")
        ):
            raise ValueError("E32 study requires full slots, D512 and top four")
        ctx.plan, ctx.tag = plan, tag
        eq, f, gq, gs, gt, gst, wq, ws, wt, wst, aq, sa, r, index = (
            third_input(x, g, w, inv)
            if ctx.third
            else pack(x, g, w, inv, 0, 0, "mixed", True)
        )
        pre, q, s = _mm(
            (aq, sa),
            (gq, gs),
            plan.gate_warps,
            "gate_" + plan.gate_path + "_row",
            r,
            experts=e,
            factors=f[:2],
        )
        slots = _mm(
            (q, s),
            (wq, ws),
            plan.gate_warps,
            k128=plan.down_k128,
            experts=e,
            factors=f[2:],
        )[0]
        if tag.startswith(("early", "fused")):
            y, zt, zs = combine(
                pre, weight, slots, ids, inv, tag.endswith("6"), tag.startswith("fused")
            )
        else:
            y = _reduce(slots, ids, weight, inv, True)
            zt = zs = None
        if ctx.both:
            aq, sa = x, eq
        ctx.save_for_backward(
            f, gt, gst, wt, wst, aq, sa, r, index, pre, q, s, weight, ids, inv, zt, zs
        )
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        f, gt, gst, wt, wst, aq, sa, r, index, pre, q, s, weight, ids, inv, zt, zs = (
            ctx.saved_tensors
        )
        plan, tag = ctx.plan, ctx.tag
        e, c = ids.shape
        fa, fg, fz, fd = f.split(1)
        if tag == "unit":
            dd, dr, buffers, ux, uw, _, sgw = _hidden_down(
                dy.contiguous(),
                index,
                weight,
                (wt, wst, fd),
                (q, s, fz),
                r,
                pre,
                plan,
                True,
                True,
                True,
                True,
                inv,
            )
        else:
            a, b, p = index.numel() * 32, dy.numel() // 16, pre.numel() // 16
            coins, rw, rx, ux, uw = torch.rand(
                512 + a + b + 2 * p, device=dy.device, dtype=torch.float32
            ).split((512, a, b, p, p))
            _, _, sgx, sgw = coins.view(4, 128).unbind()
            qr, tr, g = _scatter_dy(
                dy.contiguous(), inv, plan.paired_mode == "paired_stream"
            )
            if tag.startswith("late"):
                zt, zs = weighted(pre, weight, tag.endswith("6"))
            qt, sr, st, fr, ft = direct(g, index, r, tr, inv, rx, rw, e)
            dd = _product(
                qt, zt, st, zs, ft, [], "plain", plan.adjoint_warps, plan.dw_k128, e
            )[0]
            result = _product(
                qr,
                wt,
                sr,
                wst,
                fr,
                [weight.flatten(), pre, sgx, sgw, q, s],
                "adjoint_paired_direct" if ctx.both else "adjoint_" + plan.paired_mode,
                plan.adjoint_warps,
                False,
                e,
                16,
                True,
            )
            buffers = result[:4]
            dr = result[4].view(e, c)
        qx, tx, qw, tw = buffers
        peaks = _gradient_peaks(tx, tw)
        if ctx.both:
            ax, aw, ox, ow, xt, xs = finish(
                tx, tw, peaks, ux, uw, fg, fa, [aq, ids, sa], True
            )
        else:
            mx, mw = peaks.split(1)
            xt, xs, aw, ow, ax, ox = _reuse_pack(
                [aq, sa, fa, sgw, tw, mw, uw.view_as(tw)],
                [tx, mx, ux.view_as(tx), fg],
                e,
                True,
                True,
                plan.reuse_x or plan.x_tile,
                False,
            )
        dx = _product(
            qx, gt, ax, gst, ox, [], "plain", plan.adjoint_warps, plan.dx_k128, e
        )[0]
        dg = _product(
            qw, xt, aw, xs, ow, [], "plain", plan.adjoint_warps, plan.dw_k128, e
        )[0]
        return (
            _reduce(dx, ids, weight, inv, False),
            dg.view(e, 256, -1),
            dd.view(e, -1, 128),
            dr,
            None,
            None,
            None,
            None,
        )
