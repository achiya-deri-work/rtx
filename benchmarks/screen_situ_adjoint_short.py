"""E32 paired derivative and grouped GEMM search under optimizer-prepared weights."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import situ_eden_adjoint as adj

from . import compare_situ_floor as old
from . import probe_situ_derivative_math as math
from . import screen_situ_e32_tail as gate
from . import situ_e32_overlap as overlap

screen = old.trial.screen
original = old.screen.build
schedule = gate.schedule
paired = overlap._launch_paired


@contextmanager
def variant(key):
    code, *options = key.split("/")
    rows, digits = code.split("_")
    rows = int(rows)
    unroll, pair, bf, wide, stream = map(int, digits)
    assert rows in (16, 32) and set(digits) <= set("01")
    calls = set()

    def factory(side, width, **kw):
        assert (side, width, kw["threads"]) == ("paired", 32, 256)
        assert kw["capacity"] in (512, 1024) and kw["wide_loads"]
        calls.add("deriv")
        kw.update(threads=rows * 8, wide_loads=bool(wide), stream_reads=bool(stream))
        return math.Derivative(
            side, rows, **kw, unroll_dw=bool(unroll), ptx_pairs=bool(pair), bf=bool(bf)
        )

    def select(c, names):
        if options:
            hidden, down, _ = options
            names.update(hidden=hidden, down=down)
        calls.add("gemm")
        return schedule(c, names)

    def launch(main, dw, live, device, caller_first):
        calls.add("pair")
        return paired(
            main,
            dw,
            live,
            device,
            caller_first=bool(int(options[2])) if options else caller_first,
        )

    with (
        patch.object(adj, "CorrectedDerivative", factory),
        patch.object(gate, "schedule", select),
        patch.object(overlap, "_launch_paired", launch),
    ):
        yield
    assert calls == {"gemm", "deriv", "pair"}, calls


def build(key, plans, work, ref):
    idx = 5 if work[1].shape[1] == 512 else 0
    if key in ("current", "mx"):
        return original(old.PLANS[idx] if key == "current" else key, plans, work, ref)
    with variant(key):
        return original(old.PLANS[idx], plans, work, ref)


def sources(idx):
    return {
        **old.sources(idx),
        **{
            p.name: old.prior.signature(p)
            for p in (
                Path(__file__),
                Path(math.__file__),
                Path("benchmarks/probe_situ_scale_pair.py"),
                Path(adj.__file__),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    p.add_argument("--keys", nargs="+", required=True)
    a = p.parse_args()
    idx = 0 if a.large else 5
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        d = screen.run(idx, a.reverse, ["current", *a.keys])
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
