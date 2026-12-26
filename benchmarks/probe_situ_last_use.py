"""Screen E128 gate and down bank order with held-out comparison kept separate."""

import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from benchmarks.compare_situ_mx import capture, inputs
from benchmarks.compare_situ_step import dynamic
from benchmarks.probe_situ_bank_table import whichtest
from rtx.experimental_situ_moe import SiTUExpertSchedule


def run(idx, reverse):
    shape, _, _ = whichtest(idx)
    args, ids, inv, dy = inputs(shape)
    row = next(
        r
        for r in json.loads(Path("docs/nvfp4_goal/retention/evreg0.json").read_text())
        if r["shape"] == list(shape)
    )
    base = SiTUExpertSchedule(**row["nv"])
    trials = {"base": base}
    for order in ("gate_stream", "down_stream"):
        for joint in (True, False):
            for panel in (384, 256):
                trials[f"{order}_{int(joint)}_{panel}"] = replace(
                    base,
                    adjoint="paired_stream",
                    gate="fma",
                    wide_down=True,
                    down_panel=panel,
                    overlap_scan=order,
                    joint_scatter=joint,
                )
    graphs = {}
    for key in reversed(trials) if reverse else trials:
        nv = trials[key]

        def layer(x, g, w, v, nv=nv):
            return dynamic("nv", nv, x, g, w, (ids, v, inv))

        torch.compiler.reset()
        torch.manual_seed(321)
        graphs[key] = capture(layer, args, dy)
    for key in trials:
        torch.manual_seed(321)
        f, b, y, grads = graphs[key]
        f.replay()
        b.replay()
        if key == "base":
            state = torch.cuda.get_rng_state()
        else:
            assert torch.equal(state, torch.cuda.get_rng_state())
            for a, r in zip(
                (y, *grads), (graphs["base"][2], *graphs["base"][3]), strict=True
            ):
                assert torch.equal(a.view(torch.uint8), r.view(torch.uint8)), key
        print("compiled", key, flush=True)
    rng = random.Random(461)
    timings = {k: [] for k in graphs}
    for i in range(12):
        for k in rng.sample(list(graphs), len(graphs)):
            f, b = graphs[k][:2]
            events = [torch.cuda.Event(enable_timing=True) for _ in range(36)]
            for a in range(0, 36, 3):
                events[a].record()
                f.replay()
                events[a + 1].record()
                b.replay()
                events[a + 2].record()
            events[-1].synchronize()
            if i >= 2:
                timings[k].append(
                    [
                        1000
                        * sum(
                            events[a + l].elapsed_time(events[a + r])
                            for a in range(0, 36, 3)
                        )
                        / 12
                        for l, r in ((0, 1), (1, 2), (0, 2))
                    ]
                )
    for key, t in timings.items():
        print(
            idx, key, *(round(median(c), 2) for c in zip(*t, strict=True)), flush=True
        )
    return dict(
        shape=shape, plans={k: asdict(v) for k, v in trials.items()}, timings=timings
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        out = Path(sys.argv[1])
        with out.open("x") as f:
            json.dump(run(3, bool(int(sys.argv[2]))), f, indent=1)
