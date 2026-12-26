"""Independent fullgraph comparisons of the compact 4/6 producer and TMA GEMM."""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch

from rtx.fp4 import _packed_fp4_view

from . import compare_projection_replay_depth as depth
from . import probe_projection_compact as compact
from . import probe_projection_supply as supply


def run(reverse, choice):
    stripe, loaders, style, warps = choice

    def capture(key, inputs, depths):
        ptrs = [(a.data_ptr(), b.data_ptr()) for a, b, _ in inputs]
        assert len(set(ptrs)) == 8
        calls = []

        def dispatch(p, cfg, x, w, qx, sx, qw, sw, f):
            assert (p.m, p.n, p.k) == (4096, 512, 512)
            assert (x.data_ptr(), w.data_ptr()) in ptrs
            if torch.cuda.is_current_stream_capturing():
                calls.append((x.data_ptr(), w.data_ptr()))
            out = torch.empty_like(x)
            fn = compact.product(stripe, loaders)
            supply.pipe.launch(
                compact.pack(warps, style), p.m, p.n, x, w, f, qx, sx, qw, sw
            )
            fn(
                _packed_fp4_view(qx),
                _packed_fp4_view(qw),
                sx.view(-1, 4, 1024),
                sw.view(-1, 4, 1024),
                out,
                f,
            )
            return out

        if key == "mx":
            op, _ = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
        else:
            op = partial(
                supply.direct_projection,
                fwd=supply.Pipeline(stages=2, unroll=3, stripe=1 if reverse else 2).key,
                dx="coop_3",
                dw="64x64",
                parallel="dw_first",
                prepack=False,
            )
        torch.compiler.reset()
        with (
            patch.object(supply.pipe, "run", dispatch)
            if key == "early"
            else nullcontext()
        ):
            graphs = depth.capture_set(op, inputs, depths)
        if key == "early":
            assert calls == [p for d in depths for p in ptrs[:d]]
        return graphs

    with patch.object(depth, "capture", capture):
        r = depth.run(reverse, compare_control=True)
    r.update(
        choice=choice,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        cutlass=cutlass.__version__,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, compact.__file__, compact.bits.__file__, depth.__file__),
            )
        },
    )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--choice", default="2_2_clamp_6")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    s, m, style, w = args.choice.split("_")
    choice = (int(s), int(m), style, int(w))
    with torch.cuda.stream(torch.cuda.Stream()):
        r = run(args.reverse, choice)
    with args.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
