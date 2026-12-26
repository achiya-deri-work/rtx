"""Try cuBLASLt residual and destination layouts for the dense five-step Muon solver."""

import argparse
import ctypes as ct
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch
from cuda.pathfinder import load_nvidia_dynamic_lib

from . import profile_tail_fast as perf
from .sparse_muon_lt import FullSolver, _Plan


def geometry(layout):
    d, h, n = layout.width, layout.hidden, layout.depth
    return (
        (3 * n * d // layout.head, layout.head, d),
        (n, d, d),
        (2 * n, h, d),
        (n, d, h),
    )


class DenseSolver(FullSolver):
    """Tune only exact zero-workspace candidates and keep graph plans alive."""

    def __init__(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.lib = ct.CDLL(load_nvidia_dynamic_lib("cublasLt").abs_path)
        self.generator = torch.Generator(device=self.device).manual_seed(871)
        self.resources = ExitStack()
        self.handle = self.create("")
        self.preference = self.create("MatmulPreference")
        self.plans = {}
        self.meta = {}
        self.control = perf.fast.orthogonalize

    def prepare(self, shape, group):
        a, b, c = group["ns_coefficients"]
        tall = shape[1] > shape[2]
        n, r, k = shape[0], min(shape[1:]), max(shape[1:])

        def sample(size):
            return torch.randn(size, device=self.device, generator=self.generator)

        x = sample((n, r, k)).bfloat16()
        g = sample((n, r, r)).bfloat16()

        def candidate(*args):
            try:
                return _Plan(self, *args)
            except RuntimeError as e:
                if str(e) != "No validated zero-workspace Muon GEMM":
                    raise
                return None

        gram = candidate(x, x, 1.0, 0.0, True, False)
        poly = candidate(g, g, c, b)
        apply = candidate(x, g, 1.0, a)
        self.plans[shape] = (gram, poly, apply)
        row = {
            "shape": shape,
            "algos": [None if p is None else p.index for p in self.plans[shape]],
        }
        self.meta[shape] = row
        inp = sample(shape)
        fns = (self.control, self)
        graphs = []
        for fn in fns:
            fn(inp, group, fast_norm=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = fn(inp, group, fast_norm=True)
            graphs.append((graph, out))
        times = [[], []]
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        diffs = []
        for i in range(10):
            inp.normal_(generator=self.generator)
            if i == 2:
                inp[0].zero_()
            inp.mul_(10.0 ** (i - 6))
            for j in (i % 2, 1 - i % 2):
                events[0].record()
                graphs[j][0].replay()
                events[1].record()
                events[1].synchronize()
                times[j].append(events[0].elapsed_time(events[1]))
            diffs.append(int((graphs[0][1] != graphs[1][1]).sum()))
        ms = [median(t[2:]) for t in times]
        row.update(
            ms=ms, diffs=diffs, selected=not any(diffs) and ms[1] < ms[0] * 0.985
        )
        if not row["selected"]:
            del self.plans[shape]
        print("SOLVER", "tall" if tall else "wide", row, flush=True)

    def __call__(self, direction, group, *, fast_norm):
        if direction.shape not in self.plans:
            return self.control(direction, group, fast_norm=fast_norm)
        if (
            direction.device != self.device
            or not direction.is_contiguous()
            or direction.requires_grad
        ):
            raise ValueError("Expected a dense CUDA direction")
        tall = direction.shape[1] > direction.shape[2]
        x = direction.bfloat16()
        if tall:
            x = x.mT
        norms = (
            torch.linalg.vector_norm(x, dim=(-2, -1))
            if fast_norm and x.shape[1] == 64
            else torch.stack([v.norm() for v in x.unbind()])
        )
        x.div_(norms.clamp_min_(group["eps"])[:, None, None])
        a, b, c = group["ns_coefficients"]
        gram, poly, apply = self.plans[direction.shape]
        g = x.new_empty((len(x), x.shape[1], x.shape[1]))
        z = torch.empty_like(g)
        dst = x.new_empty(x.shape)
        for i in range(group["ns_steps"]):
            if tall and i == 0:
                # Preserve the original transposed reduction order.
                g = torch.stack([v @ v.mT for v in x.unbind()])
            elif gram is None:
                torch.bmm(x, x.mT, out=g)
            else:
                gram.run(x, x, g, g)
            if poly is None:
                torch.baddbmm(g, g, g, beta=b, alpha=c, out=z)
            else:
                poly.run(g, g, g, z)
            if apply is None or (tall and i == 0):
                dst = torch.baddbmm(x, z, x, beta=a)
            else:
                apply.run(x, z, x, dst)
            if tall and i == 0:
                x, dst = dst, torch.empty_like(dst)
            else:
                x, dst = dst, x
        return x.mT if tall else x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        solver = DenseSolver()
        group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
        for layout in (perf.layers.Layout(), perf.layers.Layout(1024, 2560, 8, 64)):
            for shape in geometry(layout):
                solver.prepare(shape, group)
        with args.dest.open("x") as f:
            json.dump(list(solver.meta.values()), f, indent=1)
