"""Recheck E36 layer candidates on independent inputs under fullgraph Inductor."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import SiTUSchedule, situ_eden
from rtx.experimental_situ_moe import (
    SHARED_SCHEDULE,
    SiTUExpertSchedule,
    situ_eden_routed_experts,
)

from .compare_situ_mx import capture, inputs
from .eden_banks import schedule


def recheck(data, family, reverse):
    routed = family == "routed"
    cls = SiTUExpertSchedule if routed else SiTUSchedule
    plans = [
        cls(**r["config"])
        for r in data["trials"]
        if r["family"] == family and r["status"] == "ok"
    ]
    selected = plans.index(cls(**data[family]))
    reference = SiTUExpertSchedule(**schedule()) if routed else SHARED_SCHEDULE
    if reference not in plans:
        plans.append(reference)
    base = plans.index(reference)
    args, ids, inv, dy = inputs((36, 1280, 6, 768, 128) if routed else (7680, 768, 768))

    def make(plan):
        def layer(x, g, w, *v):
            if routed:
                return situ_eden_routed_experts(
                    x,
                    g,
                    w,
                    (ids, v[0], inv),
                    schedule=plan,
                    route_gradient="hidden",
                    rotation_size=16,
                    square_weights=True,
                    fixed_weight_scale=True,
                )
            return situ_eden(x, g, w, schedule=plan, rotation_size=16)

        torch.compiler.reset()
        return capture(layer, args, dy)

    order = list(range(len(plans)))
    if reverse:
        order.reverse()
    graphs = {i: make(plans[i]) for i in order}
    states = []
    for i in order:
        f, b, _, _ = graphs[i]
        torch.cuda.manual_seed(937)
        f.replay()
        b.replay()
        states.append(torch.cuda.get_rng_state())
    if not all(torch.equal(states[0], s) for s in states):
        raise ValueError("RNG progression changed")
    ref = graphs[base]
    values = [ref[2], *ref[3]]
    rows = []
    for i in range(len(plans)):
        tensors = [graphs[i][2], *graphs[i][3]]
        rel = [
            float((t.float() - v.float()).norm() / v.float().norm().clamp_min(1e-20))
            for t, v in zip(tensors, values, strict=True)
        ]
        if not all(e <= 0.005 for e in rel) or rel[0] or (routed and rel[-1]):
            raise ValueError((family, i, rel))
        rows.append({"relative_l2": rel, "groups_ms": []})
    for group in range(4):
        if group:
            time.sleep(4)
        seq = order if group in (0, 3) else order[::-1]

        def sample(i):
            f, b, _, _ = graphs[i]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(12):
                f.replay()
                b.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 12

        for i in seq:
            sample(i)
        for row in rows:
            row["groups_ms"].append([])
        for i in (seq + seq[::-1]) * 2:
            rows[i]["groups_ms"][-1].append(sample(i))
    for row in rows:
        row["ms"] = median(v for g in row["groups_ms"] for v in g)
    best = min(range(len(rows)), key=lambda i: rows[i]["ms"])
    print(
        family,
        selected,
        base,
        best,
        [round(t["ms"] * 1000, 2) for t in rows],
        flush=True,
    )
    return {"selected": selected, "reference": base, "best": best, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    data = json.loads((opts.root / "selection.json").read_text())
    with torch.cuda.stream(torch.cuda.Stream()):
        result = {f: recheck(data, f, opts.reverse) for f in ("routed", "shared")}
    with (opts.root / "replay.json").open("x") as out:
        json.dump(result, out, allow_nan=False, indent=1)
