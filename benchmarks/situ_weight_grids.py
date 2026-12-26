"""H128 study of two-candidate square weight fits. Use in an isolated process."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Uint8, cute

from rtx.kernels import situ_square_weights as square

from .compare_situ_experts import memory
from .compare_situ_forward_save import plans
from .compare_situ_mx import inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic
from .situ_forward_save import study


@dataclass(frozen=True)
class Grid(square.SquareWeights):
    second: float = 6.75
    first: float = 6.0

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, square)
        a = self._e4m3_scale(peak / (Float32(self.first) * outer))
        b = self._e4m3_scale(peak / (Float32(self.second) * outer))
        l, word = self._candidate(values, a.to(Float32) * outer, square)
        r, alt = self._candidate(values, b.to(Float32) * outer, square)
        code = a.bitcast(Uint8)
        if r < l:
            code, word = b.bitcast(Uint8), alt
        return word, code


class StreamGrid(Grid):
    stream_input = True


@contextmanager
def use_grid(mode):
    # The runtime imports these two constructors inside the pack operator.
    # Restrict the change to weight packing. Each class and pair has a
    # distinct dataclass key for CuTe compilation, even in the same process.
    if mode not in ("clip", "shift"):
        yield
        return
    first = 6.0 if mode == "clip" else 4.25
    with (
        patch.object(square, "SquareWeights", partial(Grid, first=first)),
        patch.object(
            square, "StreamingSquareWeights", partial(StreamGrid, first=first)
        ),
    ):
        yield


def capture(fn, args, dy):
    fn = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        torch.autograd.grad(fn(*args), args, dy)
    mem = memory(fn, args, dy)
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(f, stream=stream):
        y = fn(*args)
    with torch.cuda.graph(b, stream=stream):
        g = torch.autograd.grad(y, args, dy)
    return (f, b, y, g), mem


def run(idx, pair):
    shape, nv, _, cfg = plans(idx)
    args, ids, inv, dy = inputs(shape)
    names = (
        ["nv", "joined6", pair]
        if pair
        else ["nv", "mixed6", "joined6", "clip", "shift"]
    )
    graphs = {}
    rows = {}
    for key in names:

        def layer(x, g, w, v, key=key):
            route = ids, v, inv
            if key == "nv":
                return dynamic("nv", nv, x, g, w, route)
            return study(
                x, g, w, route, nv, "mixed" if key == "mixed6" else "joined", True
            )

        torch.compiler.reset()
        with use_grid(key):
            graphs[key], mem = capture(layer, args, dy)
        rows[key] = {"memory": mem, "metrics": {}, "us": []}
    ref = oracle(args, ids, inv, dy)
    for k in [*graphs, *reversed(graphs)]:
        torch.manual_seed(722)
        t, err = screen(graphs[k], ref)
        rows[k]["metrics"]["normal"] = err
        rows[k]["us"].append([1000 * v for v in t])
    for k, row in rows.items():
        print(
            "screen",
            idx,
            k,
            [round(sum(a) / 2, 2) for a in zip(*row["us"], strict=True)],
            [round(x[1], 5) for x in row["metrics"]["normal"]],
            row["memory"],
            flush=True,
        )
    for i, dist in enumerate(("truncated", "uniform", "tails", "normal2")):
        torch.manual_seed(834 + i)
        with torch.no_grad():
            for t in args[1:3]:
                if dist == "truncated":
                    torch.nn.init.trunc_normal_(t, std=0.02, a=-0.04, b=0.04)
                elif dist == "uniform":
                    t.uniform_(-0.03464, 0.03464)
                else:
                    t.normal_(std=0.02)
                    if dist == "tails":
                        t[..., ::32, ::16] *= 5
            args[0].normal_()
            dy.normal_()
        ref = oracle(args, ids, inv, dy)
        for k, (f, b, y, g) in graphs.items():
            torch.manual_seed(705 + i)
            f.replay()
            b.replay()
            if k == "nv":
                state = torch.cuda.get_rng_state()
            assert torch.equal(state, torch.cuda.get_rng_state())
            assert torch.equal(y, graphs["nv"][2]) == (k in ("nv", "joined6", "mixed6"))
            scores = []
            for q, target in zip((y, *g), ref, strict=True):
                a, r = q.float().flatten(), target.float().flatten()
                err = float((a - r).norm() / r.norm())
                assert 0 < err < 0.6
                scores.append(
                    [float(torch.nn.functional.cosine_similarity(a, r, dim=0)), err]
                )
            rows[k]["metrics"][dist] = scores
    out = {"shape": shape, "config": cfg, "rows": rows, "paired": {}}
    if pair:
        for base in ("nv", "joined6"):
            t = measure({"mx": graphs[base], "nv": graphs[pair]}, ("mx", "nv"), 12)
            ratios, sp = speed(t["groups"])
            out["paired"][base] = {**t, "ratios": ratios, "speedup": sp}
            print("pair", idx, pair, base, sp, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--pair", choices=["clip", "shift"])
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "pair": a.pair,
            "rows": [],
        }
        for idx in a.indices:
            doc["rows"].append(run(idx, a.pair))
            a.dest.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
