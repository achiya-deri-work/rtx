"""Test an amortized FP32 division for 16-value MS-EDEN groups on SM120."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.eden_inverse import divide, split_inverse
from rtx.kernels.mxfp8_saved import launch


@dataclass(frozen=True)
class Audit:
    @cute.jit
    def __call__(self, out, args, n: Int32, loops: Int32, stream):
        self.kernel(out, n, loops).launch(
            grid=(n // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, out, n: Int32, loops: Int32):
        i = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        diff = Int32(0)
        for step in cutlass.range(loops):
            bits = step * n + i
            for e in cutlass.range_constexpr(3):
                # Normalized inputs, minimum guarded numerator at maximum
                # divisor exponent and minimum divisor at the top of a group.
                d = (Int32((127, 159, 63)[e] << 23) | ((bits >> 23) << 19)).bitcast(
                    Float32
                )
                hi, lo = split_inverse(d)
                x = (Int32((127, 47, 65)[e] << 23) | (bits & 0x7FFFFF)).bitcast(Float32)
                expected = nvvm.inline_ptx_hl(
                    "div.rn.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Float32],
                    read_only_args=[x, d],
                )
                diff |= expected.bitcast(Int32) ^ divide(x, hi, lo).bitcast(Int32)
                diff |= divide(Int32(-2147483648).bitcast(Float32), hi, lo).bitcast(
                    Int32
                ) ^ Int32(-2147483648)
                diff |= divide(Float32(0), hi, lo).bitcast(Int32)
        out[i] = diff


def audit():
    n = 1 << 20
    loops = (16 << 23) // n
    out = torch.full((n,), -1, device="cuda", dtype=torch.int32)
    launch(Audit(), n, loops, out)
    assert out.count_nonzero().item() == 0
    return {
        "checked": n * loops * 3,
        "signed_zeros": True,
        "mismatches": 0,
        "torch": str(torch.__version__),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = audit()
    print(result)
    with a.out.open("x") as f:
        json.dump(result, f)
