"""Hold out compiled one- and eight-call training graphs for the slot search."""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cutlass
import torch

from rtx.fp4 import _packed_fp4_view

from . import compare_projection_replay_depth as depth
from . import probe_projection_slots as slots
from . import probe_projection_supply as supply


def run(path, reverse):
    screen = json.loads(path.read_bytes())
    assert screen["source"] == slots.sources()
    assert screen["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert (
        screen["torch"] == str(torch.__version__)
        and screen["cutlass"] == cutlass.__version__
    )
    choices = {"_".join(map(str, s)): s for s in slots.plans()}
    winner = min(screen["us"], key=lambda k: median(screen["us"][k]))
    choice = choices[winner]
    if choice == slots.BASE:
        raise ValueError("Control won")
    timings = {}

    def capture(key, inputs, depths):
        start = perf_counter()
        ptrs = [(a.data_ptr(), b.data_ptr()) for a, b, _ in inputs]
        assert len(set(ptrs)) == 8
        calls = []
        if key == "mx":
            op, _ = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
        else:
            fn = slots.product(slots.BASE if key == "serial" else choice)
            op = partial(
                supply.direct_projection,
                fwd=supply.Pipeline(stages=2, unroll=3, stripe=2).key,
                dx="coop_3",
                dw="64x64",
                parallel="dw_first",
                prepack=False,
            )

        def dispatch(p, cfg, x, w, qx, sx, qw, sw, f):
            assert (p.m, p.n, p.k) == (4096, 512, 512)
            if torch.cuda.is_current_stream_capturing():
                calls.append((x.data_ptr(), w.data_ptr()))
            out = torch.empty_like(x)
            supply.pipe.launch(
                slots.compact.pack(6, "clamp"), p.m, p.n, x, w, f, qx, sx, qw, sw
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

        torch.compiler.reset()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        with (
            patch.object(supply.pipe, "run", dispatch) if key != "mx" else nullcontext()
        ):
            graphs = depth.capture_set(op, inputs, depths)
        torch.cuda.synchronize()
        if key != "mx":
            assert calls == [ptr for n in depths for ptr in ptrs[:n]]
        timings[key] = {
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated() - initial,
            "retained": torch.cuda.memory_allocated() - initial,
            "calls": len(calls),
        }
        return graphs

    with patch.object(depth, "capture", capture):
        result = depth.run(reverse, compare_control=True)
    result.update(
        setup=timings,
        choice=choice,
        base=slots.BASE,
        uuid=screen["device"],
        cutlass=cutlass.__version__,
        screen=sha256(path.read_bytes()).hexdigest(),
        source={
            **slots.sources(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(
                    Path,
                    (
                        __file__,
                        depth.__file__,
                        supply.__file__,
                        "benchmarks/compare_fused_situ_eden.py",
                    ),
                )
            },
        },
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        r = run(args.screen, args.reverse)
    with args.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
