"""Check panel sizing on E32 at 16K and 32K without changing arithmetic."""

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import compare_d512_directions as base

perf, pair, moe = base.perf, base.pair, base.moe


def run(reference, dest):
    ref, _, hashes = base.frozen.load(reference, base.ROOT / "trials" / reference.stem)
    cfg = ref["setup"]
    m = cfg["batch"] * 512
    if dest.exists() or ref["board"] != perf.job.board() or m not in (16384, 32768):
        raise ValueError("Expected fresh destination on original board")
    shape = (32, m // 8, 4, 512, 128)
    args, ids, inv, dy = pair.inputs(shape)
    _, prior, mx, row = moe.config(0)
    width = 128 if m == 32768 else 256
    candidate = replace(prior, down_panel=width, dx_panel=width)

    def capture(mode, schedule):
        def fn(x, g, w, v):
            return moe.dynamic(mode, schedule, x, g, w, (ids, v, inv))

        torch.compiler.reset()
        torch.manual_seed(321)
        return pair.capture(fn, args, dy)

    baseline = capture("nv", prior)
    challenger = capture("nv", candidate)

    def replay(graph, seed):
        torch.manual_seed(seed)
        f, b, y, g = graph
        f.replay()
        b.replay()
        return y, *g, torch.cuda.get_rng_state()

    for seed in (321, 322):
        a, b = replay(baseline, seed), replay(challenger, seed)
        if not all(torch.equal(x, y) for x, y in zip(a, b, strict=True)):
            raise ValueError("Panel changed output, gradient or random draws")
    del baseline, a, b
    gc.collect()
    torch.cuda.empty_cache()
    graphs = {"nv": challenger, "mx": capture("mx", mx)}
    oracle = pair.oracle(args, ids, inv, dy)
    checks = {k: pair.screen(v, oracle) for k, v in graphs.items()}
    del oracle
    perf.devices.observe()
    times = pair.measure(graphs, ("mx", "nv")[:: -1 if cfg["reverse"] else 1], 12)
    ratios, speed = pair.speed(times["groups"])
    print("PANEL", m, width, speed, flush=True)
    result = dict(
        shape=shape,
        nv=asdict(candidate),
        mx=row["mx"],
        checks=checks,
        matched_draws=[321, 322],
        ratios=ratios,
        speed=speed,
        board=ref["board"],
        trials=hashes,
        after=perf.devices.observe(),
        source=base.frozen.digest(Path(__file__)),
        reference=base.frozen.digest(reference),
        **times,
    )
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.reference, a.dest)
