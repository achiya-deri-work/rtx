"""Use BF16 input codes to address exact FP32 SiTU factors in the paired adjoint."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.ms_eden_paired_fp32 import PairedFP32PreparationKernel
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import divide25, sigmoid_reciprocal
from rtx.kernels.situ_eden_adjoint import CorrectedDerivative, Derivative


@dataclass(frozen=True)
class Fill:
    corrected: bool
    _tanh = Derivative._tanh

    @cute.jit
    def __call__(self, table, args, rows: Int32, width: Int32, stream):
        self.kernel(table).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, table):
        code = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        g = Uint16(code).bitcast(BFloat16).to(Float32)
        t = self._tanh(g * Float32(0.25))
        if cutlass.const_expr(self.corrected):
            s = sigmoid_reciprocal(Float32(1) + cute.exp(-g))
            v = self._tanh(divide25(g))
        else:
            s = Float32(1) / (Float32(1) + cute.exp(-g))
            v = self._tanh(g / Float32(25))
        a = Float32(4) * t * s
        table[2 * code] = a
        table[2 * code + 1] = (Float32(1) - t * t) * s + a * (Float32(1) - s)
        table[131072 + 2 * code] = Float32(25) * v
        table[131072 + 2 * code + 1] = Float32(1) - v * v


def make_table(corrected):
    table = torch.empty(262144, device="cuda")
    launch(Fill(corrected), 1, 1, table)
    return table


@dataclass(frozen=True)
class Trial(Derivative):
    lookup: int = 0
    two_term: bool = False
    zero_safe: bool = False
    corrected: bool = False
    vector_division: bool = False
    paired_sums: bool = False
    ptx_pairs: bool = False
    paired_statistics = True
    grouped_pair_statistics = PairedFP32PreparationKernel.grouped_pair_statistics

    @cute.jit
    def divide_pair(self, a, b, hi, lo):
        return nvvm.inline_ptx_hl(
            "{.reg .b64 v,x,y,t; mov.b64 v, {{$r0}, {$r1}}; mov.b64 x, {{$r2}, {$r2}};"
            "mov.b64 y, {{$r3}, {$r3}}; mul.rn.f32x2 t,v,y; fma.rn.f32x2 t,v,x,t;"
            "mov.b64 {{$w0}, {$w1}}, t;}",
            write_only_types=[Float32, Float32],
            read_only_args=[a, b, hi, lo],
        )

    original = Derivative._values
    exact = CorrectedDerivative._values

    @cute.jit
    def _values(self, g, u):
        if cutlass.const_expr(self.corrected):
            return self.exact(g, u)
        else:
            return self.original(g, u)

    @cute.jit
    def lookup_pair(self, word, table):
        g = Int32(Uint16(word))
        u = Int32(Uint16(word >> 16))
        a, da = nvvm.inline_ptx_hl(
            "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[Float32, Float32],
            read_only_args=[table.iterator + 2 * g],
        )
        if cutlass.const_expr(self.lookup == 2):
            b, db = nvvm.inline_ptx_hl(
                "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[Float32, Float32],
                read_only_args=[table.iterator + 131072 + 2 * u],
            )
        else:
            value = Uint16(word >> 16).bitcast(BFloat16).to(Float32)
            if cutlass.const_expr(self.corrected):
                v = self._tanh(divide25(value))
            else:
                v = self._tanh(value / Float32(25))
            b = Float32(25) * v
            db = Float32(1) - v * v
        return da * b, a * db


def candidate(key, corrected, *args, **kwargs):
    if key == "base":
        return (CorrectedDerivative if corrected else Derivative)(*args, **kwargs)
    modes = key.split("+")
    if set(modes) - {
        "table",
        "gate",
        "split",
        "safe",
        "math",
        "vec",
        "sums",
        "rht",
        "keep",
    }:
        raise ValueError(key)
    if "keep" in modes:
        kwargs["stream_reads"] = False
    return Trial(
        *args,
        **kwargs,
        lookup=2 if "table" in modes else int("gate" in modes),
        corrected=corrected or "math" in modes,
        two_term="split" in modes or "vec" in modes,
        vector_division="vec" in modes,
        paired_sums="sums" in modes,
        ptx_pairs="rht" in modes,
        zero_safe=corrected or "safe" in modes,
    )
