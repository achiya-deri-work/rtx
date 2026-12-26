"""One 32-byte read per lane for fixed 4/6. No shared storage or exchange.

Linear order maps lane i to the contiguous 16 values beginning at 16*i.
Swizzled order maps lane i to scale byte i, using the inverse mma128 map.
Each lane writes one word pair and one native scale byte. No tails allowed.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.kernels.eden_direct import SaveBoth
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch

from .probe_eden_pack import FastPack


@dataclass(frozen=True)
class Lane(SaveBoth):
    width: int
    threads: int
    swizzle: bool
    variant: str

    _local_candidate = FastPack._local_candidate

    @cute.jit
    def load(self, x, q, s, idx, f):
        d = self.width
        at = idx * 16
        if cutlass.const_expr(self.swizzle):
            row = (
                (idx // 1024 // (d // 128)) * 128 + idx // 16 % 32 + (idx // 4 % 4) * 32
            )
            col = (idx // 1024 % (d // 128)) * 128 + idx // 512 % 2 * 64 + idx % 4 * 16
            at = row * d + col
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + at],
        )
        t = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(8):
            t[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            t[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        self.encode(t, q, s, at, d, f)

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, f, qx, sx, qw, sw = args
        idx = cute.arch.block_idx()[0] * self.threads + cute.arch.thread_idx()[0]
        split = m * (self.width // 16)
        if idx == 0:
            f[0], f[1] = Float32(1 / 128), Float32(1 / 1024)
        if idx < split:
            self.load(x, qx, sx, idx, Float32(1 / 128))
        else:
            self.load(w, qw, sw, idx - split, Float32(1 / 1024))

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=((m + n) * (self.width // 16) // self.threads, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )


def variants(d):
    yield "base", PairPack(d, True)
    yield "rcp", FastPack(d, True, "rcp")
    for threads in (64, 128, 256):
        for swizzle in (False, True):
            for v in ("scale", "rcp"):
                yield f"{threads}_{int(swizzle)}_{v}", Lane(d, threads, swizzle, v)


def screen(n):
    m, d = 4096, 512
    x = torch.zeros(m, d, dtype=torch.bfloat16, device="cuda")
    w = x.new_zeros((n, d))
    assert x.data_ptr() % 32 == w.data_ptr() % 32 == 0
    empty = x.new_empty(0, dtype=torch.float32)
    graphs = {}
    for name, op in variants(d):
        print(name, flush=True)
        out = _pack_pair_fake(x, w, empty, True)
        args = (op, m, n, x, w, out[-1], *out[:4])
        launch(*args)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(32):
                launch(*args)
        graphs[name] = (g, out)

    def verify():
        for g, out in graphs.values():
            for t in out:
                t.view(torch.uint8).fill_(255)
            g.replay()
            for a, b in zip(out, graphs["base"][1], strict=True):
                torch.testing.assert_close(
                    a.view(torch.uint8), b.view(torch.uint8), atol=0, rtol=0
                )

    p = torch.arange(0x7F80, dtype=torch.int32).short().view(torch.bfloat16).cuda()
    for chunk in p.split(n * d // 16):
        for t in (x, w):
            t.zero_()
            block = t.view(-1, 16)[: len(chunk)]
            block[:, 0] = chunk
            block[:, 1] = -chunk
            block[:, 2:] = chunk[:, None] * torch.linspace(-1, 1, 14, device="cuda")
        verify()
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        x.normal_()
        w.normal_(std=0.02)
        verify()
    us = {key: [] for key in graphs}
    rng = Random(195)
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(18):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key][0]
            g.replay()
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            if i >= 2:
                us[key].append(a.elapsed_time(b) * 1000 / 32)
    print(n, sorted((round(median(v), 3), k) for k, v in us.items()), flush=True)
    return us


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        args.dest.write_text(
            json.dumps({n: screen(n) for n in (512, 1536)}, indent=2) + "\n"
        )
