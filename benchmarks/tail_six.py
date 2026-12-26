"""Train the /6 forward control. Run as a standalone worker with fresh JIT caches."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.eden_projection import PairPack
from rtx.kernels.situ_eden import Codec, Fused, Prepare

from . import tail_grid as grid
from .eden_qkv_source import decode
from .reference_ms_eden import fp4_rne


class Six:
    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, square)
        scale = self._e4m3_scale(peak / (Float32(6) * outer))
        _, word = self._candidate(values, scale.to(Float32) * outer, square)
        return word, scale.bitcast(Uint8)

    @cute.jit
    def prepared(self, values, outer, square: cutlass.Constexpr):
        if cutlass.const_expr(self.linear and self.mode == "down"):
            word, scale = self.only6(values, outer, square)
        else:
            word, scale = self.original46(values, outer, square)
        return word, scale

    @cute.jit
    def store(self, a, b, peak, q, s, at, h):
        outer = Float32(0.0625)
        scale = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * outer))
        _, lo = self._local_candidate(a, scale.to(Float32) * outer)
        _, hi = self._local_candidate(b, scale.to(Float32) * outer)
        s[self.scale_offset(at, h)] = scale.bitcast(Uint8)
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, lo, hi],
        )


def source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def scale(x, outer):
    return (x.abs().amax(-1, True) / (6 * outer)).clamp(2**-6, 448).to(
        torch.float8_e4m3fn
    ).float() * outer


def verify():
    tail = grid.job.tail
    eden = tail.eden
    torch.manual_seed(452)

    def sample(rows, cols, std):
        return (torch.randn(rows, cols, device="cuda") * std).bfloat16()

    x = sample(4096, 512, 1)
    gu = sample(3072, 512, 0.02)
    down = sample(512, 1536, 0.004)
    qx, sx, qw, sw, f = tail.base._pack_pair(
        x, gu, x.new_empty(0, dtype=torch.float32), True
    )

    def check(x, q, s, outer):
        v = x.float().view(x.shape[0], -1, 16)
        sc = scale(v, outer)
        ref = (fp4_rne(v * sc.reciprocal()) * sc).flatten(1).bfloat16()
        got = decode(q, s, outer)
        if not got.equal(ref):
            raise ValueError(("wrong /6 operand", x.shape, (got != ref).sum().item()))
        return x.numel()

    stats = {"x": check(x, qx, sx, f[0]), "w": check(gu, qw, sw, f[1])}
    r, ones, factors = eden._peaks(x, gu, down, 0.5, False)
    rg, rd = ones.split((gu.shape[0], down.shape[0]))
    fx, fg, fz, fd = factors.split(1)
    a = (*eden._prepare(x, [fx, r], "linear_native_row"), fx)
    b = (*eden._prepare(gu, [fg, rg], "linear_gu_row"), fg)
    w = (*eden._prepare(down, [fd, rd], "linear_down_row"), fd)
    stats["input"] = check(x.float() / r.view(-1, 1), *a)
    stats["gu"] = check(torch.stack(gu.chunk(2), 1).flatten(0, 1), *b)
    stats["down"] = check(down, *w)
    pre, _, s = eden._mm(a, b, 16, "gate_tma_row", r, factors=factors[:2])
    g, u = tail.unpack_pre(pre)
    v = tail.decoder.situ_glu(g.float(), u.float()).view(x.shape[0], -1, 16)
    ref = scale(v, fz).squeeze(-1)
    # A BF16 save rounds g/u after the internal scale selection.
    got = (
        s.float()
        .view(x.shape[0] // 128, -1, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape_as(ref)
        * fz
    )
    stats["gate_scale_agreement"] = (got == ref).float().mean().item()
    if stats["gate_scale_agreement"] < 0.93:
        raise ValueError(stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(711, 712))
    p.add_argument("--root", type=Path, default=grid.ROOT)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    grid.setup()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(PairPack, "encode46", Six.encode46),
        patch.object(Prepare, "only6", Six.encode46, create=True),
        patch.object(Prepare, "original46", Codec.encode46, create=True),
        patch.object(Prepare, "encode46", Six.prepared),
        patch.object(Fused, "_gate_store", Six.store),
    ):
        checks = verify()
        print("Verified", json.dumps(checks), flush=True)
        if not a.check:
            for batch in (8, 16):
                for depth in (16, 8):
                    for arm in ("pre", "mx_vod4"):
                        grid.run(
                            a.root,
                            a.seed,
                            depth,
                            batch,
                            arm,
                            "6",
                            extra={"source": source(), "checks": checks},
                        )
