"""Screen one cooperative scan-and-pack launch plus a private counter memset.

Only for resident cooperative grids. The grid-wide rendezvous follows the
MXFP8 cooperative GLU pattern. No training dispatch changes.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import _overlap_square, _overlap_square_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_joint_banks import JointBanks
from rtx.kernels.situ_square_weights import SquareWeights, StreamingSquareWeights

from .probe_situ_pair_peak import case, inputs


@dataclass(frozen=True)
class Resident(JointBanks):
    grid: int = 1

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.prepare(x, args, m).launch(
            grid=(self.grid, 1, 1), block=(512, 1, 1), cooperative=True, stream=stream
        )

    @cute.jit
    def peak(
        self, source, rows, width: cutlass.Constexpr, slot: cutlass.Constexpr, r, p
    ):
        warp = cute.arch.block_idx()[0] * 16 + cute.arch.warp_idx()
        bits = Int32(0)
        for i in cutlass.range(warp, rows, self.grid * 16, unroll=1):
            peak = self.peaks.peak(source, i, width)
            if cute.arch.lane_idx() == 0:
                if cutlass.const_expr(slot == 0):
                    peak = self.peaks.equalize(peak, i, r)
                bits = cutlass.max(bits, peak.bitcast(Int32) & 0x7FFFFFFF)
        if (cute.arch.lane_idx() == 0) & (warp < rows):
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[p.iterator + slot, bits],
            )

    @cute.kernel
    def prepare(self, x, args, m):
        g, w, r, f, p = args[:5]
        b = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        self.peak(x, m, self.peaks.k, 0, r, p)
        self.peak(g, Int32(2 * self.n), self.chunk, 1, r, p)
        self.peak(w, Int32(self.n), self.chunk, 3, r, p)
        cute.arch.sync_threads()
        # One counter private to this invocation. All CTAs are resident,
        # all producers release before the last arrival is observed.
        if tid == 0:
            nvvm.inline_ptx_hl(
                "{ .reg .u32 count, ignored; .reg .pred done; "
                "atom.add.acq_rel.gpu.u32 ignored, [{$r1}], 1; "
                "WAIT: ld.acquire.gpu.u32 count, [{$r1}]; "
                "setp.eq.u32 done, count, {$r0}; @!done bra WAIT; }",
                write_only_types=[],
                read_only_args=[Int32(self.grid), p.iterator + 2],
            )
        cute.arch.sync_threads()
        fx, fg, fd = (
            cute.make_rmem_tensor(1, Float32),
            cute.make_rmem_tensor(1, Float32),
            cute.make_rmem_tensor(1, Float32),
        )
        fx[0] = self.factor(p[0].bitcast(Int32))
        fg[0] = self.factor(p[1].bitcast(Int32))
        fd[0] = self.factor(p[3].bitcast(Int32))
        if (b == 0) & (tid == 0):
            f[0], f[1], f[2], f[3] = fx[0], fg[0], Float32(1 / 16), fd[0]
        count = self.tokens * self.peaks.k // 4096
        total = count + 3 * self.tiles
        for i in cutlass.range(b, total, self.grid, unroll=1):
            a, end = self.partition(i, count, total)
            tile = i - a
            if a != end:
                self.scatter.scatter_warp(
                    x, (fx, r, *args[15:]), m, a * 16 + cute.arch.warp_idx()
                )
            elif tile < 2 * self.tiles:
                self.gate.pack_block(g, (fg, *args[6:10]), tile)
            else:
                self.down.pack_block(w, (fd, *args[11:15]), tile - 2 * self.tiles)
            # Reuse the two-layout transpose scratch only after every read.
            cute.arch.sync_threads()


def resident(x, g, w, inv, dx, panel, streaming, chunk):
    n, d = x.shape
    e = g.shape[0]
    assert n % 128 == d % 256 == 0 and e * d * 128 % chunk == 0
    assert (
        inv.numel() == n * inv.shape[1]
        and max(t.data_ptr() % 16 for t in (x, g, w)) == 0
    )
    out = _overlap_square_fake(x, g, w, dx, panel, True, True, chunk, True, inverse=inv)
    r, f = out[:2]
    sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    bank = StreamingSquareWeights if streaming else SquareWeights
    op = Resident(
        bank(256, d, True, True, dx),
        bank(d, 128, False, True, panel),
        Peaks(d, 128, e * d, 0.5, True, True, e),
        n,
        True,
        True,
        chunk,
        WarpScatter(d, inv.shape[1]),
        2048,
        16,
        True,
        sm,
    )
    p = f.new_zeros(4)
    launch(
        op, n, d, x, g, w, r, f, p, f[1:2], *out[2:6], f[3:], *out[6:10], inv, *out[10:]
    )
    return out


@torch.no_grad()
def check(idx, reverse):
    shape, plan, _ = case(idx)
    (x, g, w, _), _, inv, _ = inputs(shape)
    args = x, g, w, plan.dx_panel, plan.down_panel, True, True, 2048, True, False, True

    def run(name):
        if name in ("local", "joint", "gate"):
            return _overlap_square(
                *args, True, inv, joint_mode="" if name == "gate" else name
            )
        return resident(
            x,
            g,
            w,
            inv,
            plan.dx_panel,
            plan.down_panel,
            name.startswith("stream"),
            int(name.split("_")[1]),
        )

    graphs = {}
    keys = ["gate", "local", "joint", "stream_1024", "stream_2048", "normal_2048"]
    for key in keys[::-1] if reverse else keys:
        run(key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(key)
        graphs[key] = graph, out
    for i in range(12):
        for t in (x, g, w):
            t.normal_(std=(0.0, 1e-22, 1.0, 0.02)[i % 4])
        inv.copy_(torch.randperm(inv.numel(), device="cuda").view_as(inv))
        for k in keys:
            graph, out = graphs[k]
            for t in out:
                t.view(torch.uint8).fill_(165 if k == "gate" else 90)
            graph.replay()
            for j, (a, b) in enumerate(zip(out, graphs["gate"][1], strict=True)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                    idx,
                    i,
                    k,
                    j,
                )
    sweep = torch.empty(64 * 1024**2, device="cuda")
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {}
    for reps in (16, 1):
        samples = {key: [] for key in keys}
        for i in range(26):
            for key in reversed(graphs) if i % 2 else graphs:
                graph = graphs[key][0]
                if reps == 1:
                    sweep.fill_(0.5 + i)
                else:
                    graph.replay()
                a.record()
                for _ in range(reps):
                    graph.replay()
                b.record()
                b.synchronize()
                if i >= 2:
                    samples[key].append(a.elapsed_time(b) * 1000 / reps)
        print(
            idx, reps, {k: round(median(v), 3) for k, v in samples.items()}, flush=True
        )
        times["warm" if reps > 1 else "sweep"] = samples
    return {"shape": shape, "us": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    report = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (5, 3, 6, 0, 1):
            report["rows"].append(check(idx, a.reverse))
            a.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
