"""Exact E8M4 scale from one directed multiply and a mask on SM120."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_scale_bits import producer_scale_rtz4


@cute.jit
def scale_rz(maximum: Float32):
    # 0x3e2aaaab = (1 + 2^-25) / 6. Every retained normal boundary B
    # reachable by a binary32 maximum has an exact binary32 preimage 6B.
    # The preceding input is at least 2^-24 below it in relative terms.
    # Thus the upward reciprocal cannot cross B, and truncation keeps B
    # itself. FTZ applies the existing output floor and is harmless for
    # subnormal inputs. The domain includes +0 and +inf and excludes NaNs.
    return nvvm.inline_ptx_hl(
        "{.reg .f32 q; mul.rz.ftz.f32 q, {$r0}, 0f3e2aaaab; "
        "and.b32 {$w0}, q, 0x7ff80000;}",
        write_only_types=[Float32],
        read_only_args=[maximum],
    )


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
        count = Int32(0)
        for step in cutlass.range(loops):
            bits = step * n + i
            x = bits.bitcast(Float32)
            q = nvvm.inline_ptx_hl(
                "div.rn.f32 {$w0}, {$r0}, 0f40c00000;",
                write_only_types=[Float32],
                read_only_args=[x],
            )
            expected = q.bitcast(Int32) & Int32(0x7FF80000)
            if expected < 0x00800000:
                expected = Int32(0)
            actual = scale_rz(x).bitcast(Int32)
            old = producer_scale_rtz4(x).bitcast(Int32)
            diff = diff | (actual ^ expected) | (actual ^ old)
            count += Int32(1)
        out[i] = diff
        out[n + i] = count
        if i == 0:
            out[n * 2] = scale_rz(Int32(0x7F800000).bitcast(Float32)).bitcast(Int32)


def audit():
    n = 1 << 20
    loops = 0x7F800000 // n
    out = torch.full((2 * n + 1,), -1, device="cuda", dtype=torch.int32)
    launch(Audit(), n, loops, out)
    assert out[-1].item() == 0x7F800000
    assert (out[n:-1] == loops).all().item()
    assert out[:n].count_nonzero().item() == 0
    return dict(
        checked=n * loops + 1,
        mismatches=0,
        torch=str(torch.__version__),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = audit()
    print(result)
    with a.out.open("x") as f:
        json.dump(result, f)
