"""Save square X for gate/up dW during the mixed H128 pack."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_square_weights import SquareWeights

from .situ_forward_save import fake_mixed
from .situ_one_pass import Mixed, Stream


@dataclass(frozen=True)
class Slots(SquareWeights):
    """One warp reads 16 assigned tokens by 16 features. Both GEMMs see the same codes."""

    single: bool = False

    @cute.jit
    def encode_tile(self, x, outer, r0, c0, wid, lane):
        ids, r, index, eq = outer
        k = self.width
        row = r0 + wid // 4 * 16 + lane % 16
        col = c0 + wid % 4 * 16 + lane // 16 * 8
        token = Int32(0)
        raw = ids[row]
        if (raw >= 0) & (raw < x.shape[0] // k):
            token = Int32(raw)
        if col == 0:
            r[row] = Float32(1)
            index[row] = token
            if row < x.shape[0] // k:
                eq[row] = Float32(1)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + token * k + col],
        )
        v = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            v[2 * j] = Float32(Uint16(words[j]).bitcast(BFloat16))
            v[2 * j + 1] = Float32(Uint16(words[j] >> 16).bitcast(BFloat16))
        if cutlass.const_expr(not self.single):
            return self.encode46(v, Float32(1 / 128), True)
        else:
            scale = self._e4m3_scale(self._peak(v, True) * Float32(128 / 6))
            inv = Float32(128) / scale.to(Float32)
            word = Int32(0)
            for j in cutlass.range_constexpr(4):
                word |= (
                    Int32(self._quantize_pair(v[2 * j] * inv, v[2 * j + 1] * inv)) & 255
                ) << (8 * j)
            return word, scale.bitcast(cutlass.Uint8)


@dataclass(frozen=True)
class Dual(Mixed):
    routes: int

    @property
    def xs(self):
        return self.tokens * self.inputs.width * self.routes // 4096

    @cute.jit
    def assign(self, x, ids, eq, args, m, warp):
        q, s, r, index, qt, st = args
        self.inputs.pack_block(x, ((ids, r, index, eq), q, s, qt, st), warp // 16)


@torch.library.custom_op("rtx_probe::dual_bank", mutates_args=(), device_types="cuda")
def pack(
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
    n, d = x.shape
    e, c = ids.shape
    k = inv.shape[1]
    if (
        min(n, d, e, c, k) < 1
        or d % 256
        or n % 128
        or c % 128
        or e * c != n * k
        or inv.shape != (n, k)
        or g.shape != (e, 256, d)
        or w.shape != (e, d, 128)
        or x.dtype != torch.bfloat16
        or w.dtype != x.dtype
        or g.dtype != x.dtype
        or ids.dtype != torch.int64
        or inv.dtype != torch.int64
        or any(
            t.device != x.device or not t.is_contiguous() for t in (x, g, w, ids, inv)
        )
        or max(
            n * d * k,
            g.numel(),
            (n * d * k // 4096 + 3 * e * d // 32) * (n * d * k // 4096),
        )
        >= 2**31
        or any(t and (t % 128 or t < 0 or d % t) for t in (panel, dx))
    ):
        raise ValueError("Full H128 slots required")
    x, g, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, g, w))
    outputs = fake_mixed(
        x, g, w, ids, inv, dx, panel, first, compiled, streaming, cheap
    )
    op = Dual(
        Stream(256, d, True, True, dx),
        Stream(d, 128, False, True, panel),
        Slots(c, d, False, True, 0, cheap),
        n,
        e * d // 32,
        "mixed",
        k,
    )
    launch(op, n, d, x, g, w, ids, *outputs)
    return outputs


pack.register_fake(fake_mixed)
