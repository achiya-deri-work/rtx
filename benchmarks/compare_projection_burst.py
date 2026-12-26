"""Confirm the fastest single-call schedule that holds up at eight calls."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cutlass
import torch

from . import compare_projection_warp_out as registered
from . import probe_projection_burst as burst
from .report_projection_turns import name

depth = registered.depth


def choose(samples, base):
    short, long = (samples[f"{n}_1"] for n in (1, 8))
    assert short.keys() == long.keys()
    budget = median(x[0] for x in long[base])
    candidates = [k for k in long if median(x[0] for x in long[k]) <= budget]
    return min(candidates, key=lambda k: (median(x[0] for x in short[k]), k != base))


def run(path, reverse):
    screen = json.loads(path.read_bytes())
    assert screen["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert (
        screen["torch"] == str(torch.__version__)
        and screen["cutlass"] == cutlass.__version__
    )
    assert screen["reverse"] == reverse
    live = Path(burst.live.__file__)
    assert screen["source"] == {
        **burst.sources(),
        live.name: sha256(live.read_bytes()).hexdigest(),
    }
    plans = {name(p): p for p in burst.plans()}
    assert plans.keys() == screen["us"]["1_1"].keys()
    choice = plans[choose(screen["us"], name(burst.BASE))]

    def capture(key, inputs, depths):
        if key == "mx":
            return registered.capture(key, inputs, depths)
        torch.compiler.reset()
        fn = partial(
            registered.direct_projection,
            fwd=registered.CONTROL.key,
            **registered.CONFIG,
        )
        op = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        spec = choice if key == "early" else burst.BASE
        graphs = burst.lane.capture(inputs, op, spec)
        result = {}
        for n in depths:
            f, b, buf = graphs[n]
            assert len(buf) == n * 3
            result[n] = (
                f,
                b,
                buf[:n],
                tuple(zip(buf[n::2], buf[n + 1 :: 2], strict=True)),
            )
        return result

    with (
        patch.object(burst.lane, "build", burst.build),
        patch.object(depth, "capture", capture),
    ):
        report = depth.run(reverse)
    return dict(
        report,
        uuid=screen["device"],
        screen=sha256(path.read_bytes()).hexdigest(),
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, [__file__, registered.__file__, depth.__file__])
        },
        base=burst.BASE,
        choice=choice,
        grad=registered.CONFIG,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.screen, a.reverse)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
