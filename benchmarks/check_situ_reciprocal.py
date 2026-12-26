"""Check all signed non-NaN FP32 up values and every sigmoid denominator."""

import argparse
import json
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import divide25, sigmoid_reciprocal


class Check:
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, k).launch(
            grid=(m // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, part: Int32):
        idx = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        bits = idx | (part << 24)
        mag = bits & 0x7FFFFFFF
        z = bits.bitcast(Float32)
        flags = Int32(0)
        a = divide25(z)
        b = nvvm.inline_ptx_hl(
            "div.rn.f32 {$w0}, {$r0}, 0f41c80000;",
            write_only_types=[Float32],
            read_only_args=[z],
        )
        if (mag <= 0x7F800000) & (a.bitcast(Int32) != b.bitcast(Int32)):
            flags = Int32(1)
        c = sigmoid_reciprocal(z)
        d = nvvm.inline_ptx_hl(
            "rcp.rn.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[z]
        )
        if (
            (bits >= 0x3F800000)
            & (bits <= 0x7F800000)
            & (c.bitcast(Int32) != d.bitcast(Int32))
        ):
            flags |= Int32(2)
        # OR per warp then record a pair of hit flags for each exponent block.
        for i in cutlass.range_constexpr(5):
            flags |= cute.arch.shuffle_sync_bfly(flags, 1 << i)
        if cute.arch.lane_idx() == 0:
            x[idx // 32] = flags


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    m = 2**24
    buf = torch.empty((256, m // 32), device="cuda", dtype=torch.int32)
    op = Check()
    for i in range(256):
        launch(op, m, i, buf[i])
    n = torch.stack([((buf & (1 << i)) != 0).sum(1) for i in range(2)]).cpu()
    stats = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "up_values": 2 * (0x7F800000 + 1),
        "denominators": 0x7F800000 - 0x3F800000 + 1,
        "warp_mismatches": [{i: int(v) for i, v in enumerate(row) if v} for row in n],
    }
    print(stats)
    a.out.write_text(json.dumps(stats, indent=2) + "\n")
    assert not n.any()
