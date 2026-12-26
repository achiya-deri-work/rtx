"""Check exact alternatives to the FP4 SiTU activation epilogue."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import situ_eden
from rtx.kernels.situ_eden import divide25
from rtx.kernels.situ_eden import sigmoid_reciprocal as inverse

from .probe_situ_down_store import variant
from .probe_situ_gate_overlay import trial
from .probe_situ_static_finish import run


class Gate(situ_eden.Fused):
    paired = False
    decode_bf = False
    vector = False
    correct_up = False
    fast_sig = False

    @cute.jit
    def _values(self, gate, up):
        if cutlass.const_expr(self.correct_up):
            scaled = divide25(up)
            t = self._tanh(gate * Float32(0.25))
            den = Float32(1) + cute.exp(-gate)
            if cutlass.const_expr(self.fast_sig):
                sigmoid = inverse(den)
            else:
                sigmoid = Float32(1) / den
            v = self._tanh(scaled)
            return (t * sigmoid) * (Float32(100) * v), Float32(0), Float32(0)
        else:
            return self.base_values(gate, up)

    base_values = situ_eden.Fused._values

    @cute.jit
    def _gate_store(self, a, b, peak, q, s, at, h):
        if cutlass.const_expr(self.paired):
            raw = peak.bitcast(Float32)
            p6 = cute.arch.fmax(raw / Float32(0.375), Float32(0.015625), nan=True)
            p4 = cute.arch.fmax(raw * Float32(4), Float32(0.015625), nan=True)
            pair = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Int16],
                read_only_args=[p6, p4],
            )
            c6 = Int32(pair) & 255
            c4 = (Int32(pair) >> 8) & 255
            f6 = (Int32(116 << 23) + (c6 << 20)).bitcast(Float32)
            f4 = (Int32(116 << 23) + (c4 << 20)).bitcast(Float32)
            a6, lo = self._local_candidate(a, f6)
            b6, hi = self._local_candidate(b, f6)
            a4, alt_lo = self._local_candidate(a, f4)
            b4, alt_hi = self._local_candidate(b, f4)
            code = c6
            if a4 + b4 < a6 + b6:
                code, lo, hi = c4, alt_lo, alt_hi
            s[self.scale_offset(at, h)] = Uint8(code)
            nvvm.inline_ptx_hl(
                "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[q.iterator + at // 2, lo, hi],
            )
        else:
            self.original_store(a, b, peak, q, s, at, h)

    original_store = situ_eden.Codec._gate_store
    original_candidate = situ_eden.Codec._local_candidate

    @cute.jit
    def _local_candidate(self, values, factor):
        if cutlass.const_expr(self.decode_bf):
            inv = Float32(1) / factor
            word = Int32(0)
            loss = Float32(0)
            for j in cutlass.range_constexpr(4):
                a, b = values[2 * j], values[2 * j + 1]
                if cutlass.const_expr(self.vector):
                    u, v = nvvm.inline_ptx_hl(
                        "{.reg .b64 val,inv,scaled; mov.b64 val, {{$r0}, {$r1}}; mov.b64 inv, {{$r2}, {$r2}}; "
                        "mul.rn.f32x2 scaled, val, inv; mov.b64 {{$w0}, {$w1}}, scaled;}",
                        write_only_types=[Float32, Float32],
                        read_only_args=[a, b, inv],
                    )
                else:
                    u, v = a * inv, b * inv
                code, bits = nvvm.inline_ptx_hl(
                    "{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, {$r1}, {$r0}; "
                    "cvt.rn.bf16x2.e2m1x2 {$w1}, q; mov.b32 {$w0}, {q,0,0,0};}",
                    write_only_types=[Int32, Uint32],
                    read_only_args=[u, v],
                )
                word |= code << (8 * j)
                da = a - (bits << 16).bitcast(Float32) * factor
                db = b - (bits & Uint32(0xFFFF0000)).bitcast(Float32) * factor
                loss += da * da + db * db
            return loss, word
        else:
            return self.original_candidate(values, factor)


@contextmanager
def mode(label):
    from rtx.kernels import situ_eden_adjoint  # noqa: F401

    base = situ_eden.Fused

    def build(problem, config, mode, route_dot=False):
        if mode != "gate_tma_row" or label == "base":
            return base(problem, config, mode, route_dot)
        op = Gate(problem, config, mode, route_dot)
        op.fast_sig = "sig" in label
        op.correct_up = "correct" in label
        op.paired = "pair" in label
        op.decode_bf = "bf" in label
        op.vector = "vec" in label
        return op

    situ_eden.compile_fused.cache_clear()
    try:
        with (
            patch.object(situ_eden, "Fused", build),
            variant("double") if "double" in label else nullcontext(),
        ):
            yield
    finally:
        situ_eden.compile_fused.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--correct", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--inference", action="store_true")
    p.add_argument(
        "--layer",
        nargs="+",
        choices=[
            "pair",
            "bf",
            "pair_bf",
            "pair_bf_vec",
            "correct",
            "correct_pair",
            "correct_pair_bf",
            "correct_sig",
            "correct_sig_pair",
            "correct_sig_double",
            "correct_sig_pair_double",
        ],
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in a.indices:
            if a.layer:
                rows.append(
                    run(
                        idx,
                        a.reverse,
                        contexts={name: partial(mode, name) for name in a.layer},
                    )
                )
            else:
                labels = ["base", "pair", "bf", "pair_bf", "pair_bf_vec"]
                if a.correct:
                    labels = ["base", "correct", "correct_sig", "correct_sig_pair"]
                if a.reverse:
                    labels[1:] = reversed(labels[1:])
                rows.append(
                    trial(
                        idx,
                        not a.inference,
                        "math",
                        variants=[(name,) for name in labels],
                        context=mode,
                    )
                )
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
