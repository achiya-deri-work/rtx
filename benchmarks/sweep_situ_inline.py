"""Screen independent CTA dimensions and buffer depths with frozen assignments."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import FrozenNV
from rtx._inline_situ import inline_bank, schedules

from .compare_situ_inline_gate import CASES, capture, inputs, measure
from .situ_inline_gate import run


@torch.inference_mode()
def sweep(idx, limit):
    shape = CASES[idx]
    print(shape, flush=True)
    (x, g, w, v), ids, inv, _ = inputs(shape)
    bank = FrozenNV(g, w)
    args = x, ids, v, inv
    graphs = {"prior": capture(run, bank, *args, 16, 2, whole=True, copies=4)}
    plans = schedules(x.size(1), ids.size(1))
    builds = {}
    if limit:
        plans = plans[:limit]
    for cfg in plans:
        print(cfg.name, flush=True)
        start = time.monotonic()
        graphs[cfg.name] = capture(
            inline_bank,
            *args,
            bank.g,
            bank.sg,
            bank.b,
            bank.sb,
            bank.outer,
            cfg.name,
            False,
            copies=4,
        )
        builds[cfg.name] = time.monotonic() - start
    for scale in (0.0, 1e-4, 3.0, 1.0):
        x.normal_(std=scale)
        v.uniform_()
        ids.add_(1).remainder_(len(x))
        inv.copy_(inv.roll(1, 0))
        ref = bank(*args)
        for key, (graph, out) in graphs.items():
            graph.replay()
            torch.testing.assert_close(
                out, ref, atol=0, rtol=0, msg=lambda m, key=key: key + " " + m
            )
    rng = random.Random(1452)
    times = {key: [] for key in graphs}
    for i in range(9):
        for key in rng.sample(list(graphs), len(graphs)):
            val = measure(graphs[key][0], 32) / 4
            if i:
                times[key].append(val)
    print(
        "winner",
        sorted((round(median(t), 4), key) for key, t in times.items())[:4],
        flush=True,
    )
    return {"shape": shape, "index": idx, "compile_s": builds, "us": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = {
            "torch": str(torch.__version__),
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "rows": [],
        }
        for idx in a.ids:
            report["rows"].append(sweep(idx, a.limit))
            a.out.write_text(json.dumps(report, indent=2, allow_nan=False))
