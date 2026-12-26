"""Small dynamic-weight inference with the same SiTU paths as training."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx.models.decoder import situ_glu

from .compare_situ_inference import SHAPES, capture, measure
from .compare_situ_mx import SiTUExpertSchedule, candidate, inputs


@torch.inference_mode()
def compare(shape):
    args, ids, inv, _ = inputs(shape)
    x, gu, w, v = (t.float() for t in args)
    z = situ_glu(*(x[ids] @ gu.mT).chunk(2, -1), 4.0, 25.0)
    ref = ((z @ w.mT) * v[..., None]).flatten(0, 1)[inv].sum(1)
    winners = {}
    trials = {"mx": [], "nv": []}
    for i in range(2):
        for arm in ("mx", "nv") if not i else ("nv", "mx"):
            fn, cfg = candidate("moe", arm, asdict(SiTUExpertSchedule()), i, ids, inv)
            graph, out = capture(fn, args)
            err = float((out.float() - ref).norm() / ref.norm())
            assert err < (0.15 if arm == "mx" else 0.55)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            obs = []
            for _ in range(7):
                events[0].record()
                for _ in range(32):
                    graph.replay()
                events[1].record()
                events[1].synchronize()
                obs.append(events[0].elapsed_time(events[1]) / 32)
            t = median(obs[2:])
            trials[arm].append({"ms": t, "error": err, "config": cfg})
            if arm not in winners or t < winners[arm][0]:
                winners[arm] = (t, i, graph, out)
    timing = measure({"A": winners["mx"][2], "B": winners["nv"][2]}, 32)
    print(shape, timing["speedup"], flush=True)
    return {
        "shape": shape,
        "tokens": len(x),
        "selected": {a: t[1] for a, t in winners.items()},
        "trials": trials,
        **timing,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    a = p.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "A": "mx",
        "B": "nv",
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in SHAPES[a.start :]:
            torch.compiler.reset()
            report["rows"].append(compare(shape))
            a.output.write_text(json.dumps(report, allow_nan=False) + "\n")
