"""Try issuing independent routed reads before the serial weighted sum."""

import argparse
import json
import random
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute

from rtx.kernels import mxfp8_moe_token_reduce as reduce

from .compare_situ_mx import inputs
from .probe_situ_bank_table import whichtest
from .probe_situ_static_finish import run


class Early(reduce.TokenReduce):
    direct = False

    @cute.kernel
    def kernel(self, source, inverse, weights, out):
        lane = cute.arch.lane_idx()
        tid = cute.arch.thread_idx()[0]
        group = (
            cute.arch.block_idx()[0] * (self.threads // self.lanes) + tid // self.lanes
        )
        row = group // self.stripes
        first = lane - lane % self.lanes
        col = group % self.stripes * self.stripe + lane % self.lanes * self.width
        slot = Int32(-1)
        weight = Float32(0)
        if lane % self.lanes < self.k:
            slot = Int32(inverse[row, lane % self.lanes])
            if slot >= 0 and slot < self.e * self.c:
                weight = weights.iterator[slot]
            else:
                slot = Int32(-1)
        values = cute.make_rmem_tensor((self.width, self.k), BFloat16)
        slots = cute.make_rmem_tensor(self.k, Int32)
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=self.width * 16
        )
        for j in cutlass.range_constexpr(self.k):
            slots[j] = cute.arch.shuffle_sync(slot, first + j)
            idx = cutlass.max(slots[j], Int32(0)) * self.d + col
            vec = cute.make_layout(self.width)
            src = cute.make_tensor(
                source.iterator + cute.assume(idx, divby=self.width), vec
            )
            dst = cute.make_tensor(values.iterator + j * self.width, vec)
            cute.copy(atom, src, dst)
        total = cute.make_rmem_tensor(self.width, Float32)
        total.fill(Float32(0))
        for j in cutlass.range_constexpr(self.k):
            w = cute.arch.shuffle_sync(weight, first + j)
            for i in cutlass.range_constexpr(self.width):
                v = Float32(values[i, j])
                if cutlass.const_expr(self.direct):
                    if slots[j] < 0:
                        v = Float32(0)
                    total[i] += w * v
                elif slots[j] >= 0:
                    total[i] += w * v
        store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
        )
        for i in cutlass.range_constexpr(0, self.width, 4):
            off = cute.assume(row * out.stride[0] + col + i, divby=4)
            layout = cute.make_layout(4)
            cute.copy(
                store,
                cute.make_tensor(total.iterator + i, layout),
                cute.make_tensor(out.iterator + off, layout),
            )


def build(label, n, panel, e, c, k, storage_c, width, combine=True):
    th, vals, lanes, direct = CONFIGS[label]
    assert storage_c == c and k <= lanes and panel % (vals * lanes) == 0
    assert n % (th // lanes) == 0
    op = Early(n, panel, e, c, k, th, "combine", c, vals, lanes)
    op.direct = direct
    return reduce._compile(op, n, panel, e, c, k, c, "combine", vals * 2, 16, width)


CONFIGS = {
    f"early_{t}_{v}_{l}_{mode}": (t, v, l, mode == "mask")
    for t in [128, 64, 256]
    for v, l in [(4, 32), (8, 16), (4, 16)]
    for mode in ["mask", "skip"]
}


@contextmanager
def variant(label):
    original = reduce.compile_panel_reduce

    @lru_cache(maxsize=32)
    def compile_fn(*args):
        if not args[-1]:
            return original(*args)
        return build(label, *args)

    with patch.object(reduce, "compile_panel_reduce", compile_fn):
        yield


def probe(idx):
    shape, plan, _ = whichtest(idx)
    e, c, k, d, _h = shape
    n = e * c // k
    panel = plan["down_panel"] or d
    tensors, ids, inv, _dy = inputs(shape)
    weights = tensors[-1].detach()
    src = torch.randn(e * c, panel, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(n, d, dtype=torch.float32, device="cuda")[:, :panel]
    args = (n, panel, e, c, k, c, d, True)
    base = reduce.compile_panel_reduce(*args)
    graphs = {}
    for label in ["base", *CONFIGS]:
        op = base if label == "base" else build(label, *args)
        g = torch.cuda.CUDAGraph()

        def call(op=op):
            op(src, ids, inv, weights, src, out, weights)

        call()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            call()
        graphs[label] = g
    original = inv.clone()
    for j in range(3):
        if j:
            src.normal_()
            weights.normal_()
            inv.copy_(torch.randint(-2, e * c + 1, inv.shape, device="cuda"))
            inv[0].fill_(-1)
            inv[2].fill_(e * c)
        for name, g in graphs.items():
            out.fill_(float("nan"))
            g.replay()
            if name == "base":
                expected = out.clone()
            else:
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
    inv.copy_(original)
    sweep = torch.empty(128 * 2**20, device="cuda", dtype=torch.uint8)
    samples = {}
    rng = random.Random(512)
    for cold in [False, True]:
        trial = {name: [] for name in graphs}
        events = []
        for j in range(24):
            for name in rng.sample(list(graphs), len(graphs)):
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                count = 1 if cold else 32
                if cold:
                    sweep.fill_(j)
                a.record()
                for _ in range(count):
                    graphs[name].replay()
                b.record()
                if j >= 4:
                    events.append((name, a, b))
        torch.cuda.synchronize()
        for name, a, b in events:
            trial[name].append(a.elapsed_time(b) * 1000 / count)
        samples["cold" if cold else "warm"] = trial
        print(
            idx,
            cold,
            sorted(
                ((name, round(median(times), 3)) for name, times in trial.items()),
                key=lambda x: x[1],
            ),
            flush=True,
        )
    return {"shape": shape, "panel": panel, "us": samples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--layer", nargs="+", choices=list(CONFIGS))
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            if a.layer:
                rows.append(
                    run(
                        idx,
                        a.reverse,
                        contexts={label: partial(variant, label) for label in a.layer},
                    )
                )
            else:
                rows.append(probe(idx))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
