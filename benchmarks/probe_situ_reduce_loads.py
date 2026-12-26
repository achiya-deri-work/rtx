"""Independent routed payload reads before ordered FP32 reduction."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute

from rtx.kernels import mxfp8_moe_token_reduce as reduce

from .compare_situ_experts import H128_TRAINING, sample


class ReadAhead(reduce.TokenReduce):
    """One warp spans 32*width adjacent channels of one token.

    The compact inverse table is shared across all channels of a token.
    Stage the unweighted data in thread registers. Only the final accumulation
    depends on route weights. A missing route issues a safe load and is skipped.
    """

    broadcast = True

    @cute.kernel
    def kernel(self, source, inverse, weights, out):
        lane = cute.arch.lane_idx()
        warp = cute.arch.block_idx()[0] * (self.threads // 32) + cute.arch.warp_idx()
        token = warp // self.stripes
        col = (warp % self.stripes * 32 + lane) * self.width
        rows = cute.make_rmem_tensor(self.k, Int32)
        scales = cute.make_rmem_tensor(self.k, Float32)
        values = cute.make_rmem_tensor((self.width, self.k), BFloat16)
        if cutlass.const_expr(self.broadcast):
            row = Int32(-1)
            if lane < self.k:
                row = Int32(inverse[token, lane])
            for j in cutlass.range_constexpr(self.k):
                rows[j] = cute.arch.shuffle_sync(row, j)
        else:
            for j in cutlass.range_constexpr(self.k):
                rows[j] = Int32(inverse[token, j])
        load = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=16 * self.width
        )
        for j in cutlass.range_constexpr(self.k):
            pos = cutlass.min(
                cutlass.max(rows[j], Int32(0)), Int32(self.e * self.c - 1)
            )
            off = cute.assume(pos * self.d + col, divby=self.width)
            src = cute.make_tensor(source.iterator + off, cute.make_layout(self.width))
            cute.copy(load, src, values[None, j])
        if cutlass.const_expr(self.kind == "combine"):
            if cutlass.const_expr(self.broadcast):
                weight = Float32(0)
                if row >= 0 and row < self.e * self.c:
                    weight = weights[row // self.c, row % self.c]
                for j in cutlass.range_constexpr(self.k):
                    scales[j] = cute.arch.shuffle_sync(weight, j)
            else:
                for j in cutlass.range_constexpr(self.k):
                    pos = cutlass.min(
                        cutlass.max(rows[j], Int32(0)), Int32(self.e * self.c - 1)
                    )
                    scales[j] = weights[pos // self.c, pos % self.c]
        acc = cute.make_rmem_tensor(self.width, Float32)
        acc.fill(Float32(0))
        for j in cutlass.range_constexpr(self.k):
            if rows[j] >= 0 and rows[j] < self.e * self.c:
                for i in cutlass.range_constexpr(self.width):
                    term = Float32(values[i, j])
                    if cutlass.const_expr(self.kind == "combine"):
                        term *= scales[j]
                    acc[i] += term

        store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.out_type,
            num_bits_per_copy=self.out_width * self.out_type.width,
        )
        layout = cute.make_layout(self.out_width)
        for start in cutlass.range_constexpr(0, self.width, self.out_width):
            vals = cute.make_rmem_tensor(self.out_width, self.out_type)
            for i in cutlass.range_constexpr(self.out_width):
                vals[i] = self.out_type(acc[start + i])
            offset = cute.assume(
                token * out.stride[0] + col + start, divby=self.out_width
            )
            dst = cute.make_tensor(out.iterator + offset, layout)
            cute.copy(store, vals, dst)


class Direct(ReadAhead):
    broadcast = False


def compile_for(tag, n, panel, e, c, k, d, kind):
    threads, width, layout = tag.split("_")
    threads, width = int(threads), int(width)
    assert panel % (width * 32) == 0 and n * panel % (threads * width) == 0 and k <= 32
    cls = {"base": reduce.TokenReduce, "warp": ReadAhead, "direct": Direct}[layout]
    op = cls(n, panel, e, c, k, threads, kind, c, width, 32)
    return reduce._compile(
        op,
        n,
        panel,
        e,
        c,
        k,
        c,
        kind,
        width * 2,
        op.out_width * (4 if kind == "combine" else 2),
        d,
    )


def screen(index, kind):
    shape = H128_TRAINING[index]
    e, c, k, d, _ = shape
    args, ids, inv, _ = sample(*shape)
    n = inv.shape[0]
    panel = {3: 384, 1: 384, 6: 512}.get(index, d) if kind == "combine" else d
    w = args[-1].detach()
    src = torch.randn(e * c, panel, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(
        n,
        d,
        dtype=torch.float32 if kind == "combine" else torch.bfloat16,
        device="cuda",
    )[:, -panel:]
    graphs = {}
    for width in (4, 8):
        if panel % (32 * width):
            continue
        for threads in (128, 256):
            for layout in ("base", "warp", "direct"):
                tag = f"{threads}_{width}_{layout}"
                run = compile_for(tag, n, panel, e, c, k, d, kind)
                values = (src, ids, inv, w, src, out, w)
                run(*values)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    run(*values)
                graphs[tag] = graph
    saved = inv.clone()
    for mask in (False, True):
        if mask:
            inv[::5, 0] = -1
            inv[1::5, 1] = e * c
        for tag, graph in graphs.items():
            out.fill_(float("nan"))
            graph.replay()
            if tag == "128_4_base":
                expected = out.clone()
            elif not torch.equal(expected, out):
                raise ValueError(
                    (index, kind, tag, mask, (expected - out).abs().max().item())
                )
    inv.copy_(saved)
    rng = random.Random(712)
    data = {}
    for cold in (False, True):
        sweep = torch.empty(64 * 1024**2, device="cuda", dtype=torch.float32)
        count = 1 if cold else 24
        times = data["cold" if cold else "warm"] = {k: [] for k in graphs}
        for i in range(31):
            for tag in rng.sample(list(graphs), len(graphs)):
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                if cold:
                    sweep.fill_(i)
                else:
                    graphs[tag].replay()
                a.record()
                for _ in range(count):
                    graphs[tag].replay()
                b.record()
                b.synchronize()
                if i >= 3:
                    times[tag].append(a.elapsed_time(b) * 1000 / count)
        print(
            index,
            kind,
            cold,
            {k: round(median(v), 2) for k, v in times.items()},
            flush=True,
        )
    return {"shape": shape, "panel": panel, "kind": kind, "us": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            for direction in ("combine", "dx"):
                results.append(screen(idx, direction))
                a.out.write_text(json.dumps(results, indent=2) + "\n")
