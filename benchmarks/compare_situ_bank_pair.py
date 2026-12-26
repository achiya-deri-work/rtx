"""One finalizer for both E32 banks while retaining their original allocations."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass import Float32, Int32, cute

from rtx.kernels.situ_eden_peaks import _block_max

from . import compare_situ_e32_pack as task

ROOT = task.ROOT / "pair"


@dataclass(frozen=True)
class FinishPair:
    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args, n).launch(grid=(2, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def publish(self, peaks, outer, flag, n):
        top = _block_max(peaks, Int32(0), n)
        if cute.arch.thread_idx()[0] == 0:
            factor = peaks[n] * Float32(1 / 768)
            value = top.bitcast(Float32)
            outer[0] = factor
            peaks[n] = cute.arch.fmax(value, Float32(1e-20), nan=True)
            if not (value <= factor * Float32(1792)):
                flag[0] = Int32(1)

    @cute.kernel
    def kernel(self, x, args, n: Int32):
        a, b, y, c, d = args
        if cute.arch.block_idx()[0] == 0:
            self.publish(x, a, b, 2 * n)
        else:
            self.publish(y, c, d, n)


class Pair:
    def __init__(self, writers, chunk):
        a, b = writers
        self.n = b.peaks.numel() - 1
        if chunk != 0 or a.peaks.numel() != 2 * self.n + 1 or self.n % 4 or self.n <= 0:
            raise ValueError("Expected two full peak summaries in gate/down order")
        self.args = (a.peaks, a.outer, a.violation, b.peaks, b.outer, b.violation)

    def publish(self):
        task.batch.launch(FinishPair(), self.n, 1, *self.args)


def run(i, reverse):
    with patch.object(task.batch, "Banks", Pair):
        data = task.run(i, reverse)
    data["pair"] = task.tuned.signature(Path(__file__))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0, 5) if a.reverse else (5, 0):
            dest = a.out / f"pack{i}gpu{int(a.reverse)}.json"
            if dest.exists():
                raise FileExistsError(dest)
            data = run(i, a.reverse)
            with dest.open("x") as f:
                json.dump(data, f, allow_nan=False)
