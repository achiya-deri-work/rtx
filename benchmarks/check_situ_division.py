"""Bit-compare the equalizer on all finite BF16 inputs and legal row peaks."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter

from .situ_dual_fit import ReuseDivision


@dataclass(frozen=True)
class Check:
    codec: WarpScatter

    @cute.jit
    def __call__(self, x, args, rows: Int32, width: Int32, stream):
        self.compute(x, args, width).launch(
            grid=(width // 1024, rows, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def compute(self, x, args, width: Int32):
        eq, output = args
        row = cute.arch.block_idx()[1]
        start = (cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]) * 8
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + start],
        )
        result = self.codec.equalized(words, eq[row])
        for j in cutlass.range_constexpr(8):
            output[row * width + start + j] = result[j]


def check():
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    finite = torch.isfinite(values)
    peaks = values[(values >= 2**-12) & (values <= 2**12)]
    eqs = peaks.double().sqrt().float()
    assert len(eqs) == 3073 and finite.sum().item() == 65280
    # Pad the two nonfinite ranges to whole warps. Keep signed zero.
    x = torch.where(finite, values, 0.0)
    for eq in eqs.split(256):
        results = []
        for cls in (WarpScatter, ReuseDivision):
            out = torch.empty((len(eq), len(x)), device="cuda", dtype=torch.float32)
            launch(Check(cls(256, 4)), len(eq), len(x), x, eq, out)
            results.append(out.view(torch.int32))
        if not torch.equal(*results):
            bad = (results[0] != results[1]).nonzero()
            i, j = bad[0].tolist()
            raise ValueError(
                (len(bad), x[j], eq[i], results[0][i, j], results[1][i, j])
            )
    return {
        "finite": 65280,
        "equalizers": len(eqs),
        "comparisons": 65280 * len(eqs),
        "mismatches": 0,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = check()
    print(result)
    with a.out.open("x") as f:
        json.dump(result, f)
