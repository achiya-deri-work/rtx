"""First-hit, process restart, and independent paired graph trials for frozen H128."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import rtx
from rtx._frozen_situ import FrozenMX, FrozenNV, _plans, _with_inline
from rtx.autotune.frozen_situ import select_plan

from .compare_situ_inline_gate import (
    CASES,
    capture,
    inputs,
    measure,
    mx_experts,
    run,
    trial,
)


def tune(idx, folder, reload):
    shape = CASES[idx]
    (x, g, w, v), ids, inv, _ = inputs(shape)
    args = x, ids, v, inv
    bank = FrozenNV(g, w)
    plans = _plans(x, ids, inv)
    winners, timings = {}, {}
    cache = folder / str(idx)

    def snapshot():
        return {f: f.read_bytes() for f in cache.rglob("*.jsonl")}

    before = snapshot()
    policy = rtx.AutotunePolicy.preset(
        "extensive", samples=9, calls_per_sample=64
    ).for_pass()
    for key, space in (("A", plans), ("B", _with_inline(plans, bank, x, ids, inv))):
        start = perf_counter()
        winners[key] = select_plan(bank, args, space, 0, policy, cache)
        torch.cuda.synchronize()
        timings[key] = perf_counter() - start
    if reload and (not before or before != snapshot()):
        raise AssertionError("New tuning trials after process restart")
    observed = {}
    for line in (cache / "frozen_situ/observations.jsonl").read_text().splitlines():
        record = json.loads(line)
        outcome = record["outcome"]
        if outcome["status"] != "ok":
            raise AssertionError(outcome)
        observed.setdefault(record["context_id"], {})[record["config"]["gate"]] = {
            k: outcome[k] for k in ("median_ms", "timings_ms", "compile_ms")
        }
    if len(observed) != 2:
        raise AssertionError("Expected separate contexts")
    result = {
        "index": idx,
        "shape": shape,
        "selected": {k: p.gate for k, p in winners.items()},
        "selection_s": timings,
        "trials": observed,
    }
    print(idx, result["selected"], timings, flush=True)
    return result, bank, args, g, w, winners


def build(idx, reverse, copies, *, folder, cold):
    row, bank, args, g, w, winners = tune(idx, folder, True)
    if row["selected"] != cold[str(idx)]["selected"]:
        raise AssertionError("Plan changed after restart")
    x, ids, v, inv = args
    graphs = {k: capture(bank, *args, p, copies=copies) for k, p in winners.items()}
    graphs["I"] = capture(run, bank, *args, 16, 2, whole=True, copies=copies)
    mx = [FrozenMX(g, w, mx_experts(i, ids.size(1))) for i in range(2)]
    controls = [capture(m, *args, copies=copies) for m in mx]
    row["mx_screen_us"] = [
        [measure(graph, 32) / copies for _ in range(7)] for graph, _ in controls
    ]
    best = min(range(2), key=lambda i: median(row["mx_screen_us"][i]))
    graphs["M"] = controls[best]
    row["selected"].update(M=f"mx{best}", I="whole2")
    for scale in (0.0, 0.01, 4.0, 1.0):
        x.normal_(std=scale)
        v.uniform_()
        ids.add_(1).remainder_(len(x))
        inv.copy_(inv.roll(1, 0))
        ref = bank(*args)
        for key, (graph, output) in graphs.items():
            graph.replay()
            assert output.isfinite().all()
            if key != "M":
                torch.testing.assert_close(output, ref, atol=0, rtol=0)
    row["groups"] = []
    return row, (args, bank, mx, graphs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    a.repeats, a.copies = 128, 8
    a.out = a.folder / "heldout.json"
    cold_file = a.folder / "cold.json"
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if a.reload:
            if a.out.exists():
                raise FileExistsError(a.out)
            trial(
                a,
                partial(build, folder=a.folder, cold=json.loads(cold_file.read_text())),
            )
        else:
            a.folder.mkdir()
            cold = {}
            for idx in a.ids:
                cold[idx] = tune(idx, a.folder, False)[0]
                cold_file.write_text(json.dumps(cold, indent=2, allow_nan=False))
