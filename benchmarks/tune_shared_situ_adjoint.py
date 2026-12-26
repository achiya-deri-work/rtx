"""Compare shared H512 weight-gradient tiles with the forward schedule held fixed."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from . import compare_situ_mx as pair
from . import tune_situ_h128_front as front
from .tune_e32_stack import select


def candidates(base):
    """Both dW tiles share the K-loop flag when their tile is implicit."""
    if base["adjoint_path"] != "paired_wide":
        raise ValueError("Expected a joined dense schedule")
    tiles = ("64x128", "64x64", "")
    for down, gu in product(tiles, ("", "64x64", "64x128")):
        yield dict(base, down_dw_tile=down, gu_dw_tile=gu)
        if not down or not gu:
            yield dict(base, down_dw_tile=down, gu_dw_tile=gu, dw_k128=True)
    for joint in ("64x64x256", "64x64x128"):
        yield dict(base, joint_tile=joint, down_dw_tile="64x64", gu_dw_tile="64x64")


def search(m, anchor, reverse):
    args, dy = front.inputs(m, 512, "shared", 8213)
    graphs, rows = [], []
    for p in candidates(anchor):
        graph = front.build("nv", "shared", p, args, dy)
        values = front.replay(graph, 67)
        if not graphs:
            ref = values
        rows.append({"p": p, "err": front.errors(ref, values), "ms": []})
        graphs.append(graph)
    for t in range(10):
        indices = list(range(len(rows)))
        shift = (t * 5) % len(rows)
        order = indices[shift:] + indices[:shift]
        if (t % 2) ^ reverse:
            order.reverse()
        for idx, ms in front.timed(graphs, order, 16):
            rows[idx]["ms"].append(ms)
    chosen = select(rows)
    print(
        "screen",
        m,
        [round(median(r["ms"]) * 1000, 2) for r in rows],
        chosen,
        flush=True,
    )
    return rows, chosen


def compare(study, reverse):
    m = study["tokens"]
    base = study["selected"]["sharednv"]
    start = monotonic()
    rows, chosen = search(m, base, reverse)
    seconds = monotonic() - start
    args, dy = front.inputs(m, 512, "shared", 8214)
    ref = pair.oracle(args, None, None, dy)
    labels = ["old", "nv", "mx"]
    if reverse:
        labels.reverse()
    graphs, oracles = {}, {}
    plans = {"old": base, "nv": chosen, "mx": study["selected"]["sharedmx"]}
    for key in labels:
        torch.compiler.reset()
        f = front.operator("mx" if key == "mx" else "nv", "shared", plans[key], args)
        graphs[key] = pair.capture(f, args, dy)
        torch.cuda.manual_seed(321)
        oracles[key] = pair.screen(graphs[key], ref)[1]
    for seed in (711, 712, 713):
        outputs = []
        for k in ("old", "nv"):
            torch.cuda.manual_seed(seed)
            f, b, y, grads = graphs[k]
            f.replay()
            b.replay()
            outputs.append((y, *grads, torch.cuda.get_rng_state()))
        assert all(torch.equal(a, b) for a, b in zip(*outputs, strict=True))
    measurements = {}
    for key in ("old", "mx"):
        order = (key, "nv") if not reverse else ("nv", key)
        result = pair.measure(graphs, order, 12)
        groups, speed = pair.speed(
            [
                [("mx" if name == key else "nv", *times) for name, *times in group]
                for group in result["groups"]
            ]
        )
        print(key, "over nv", speed, flush=True)
        measurements[key] = {"speed": speed, "ratios": groups, **result}
    return {
        "device": study["device"],
        "tokens": m,
        "torch": study["torch"],
        "reverse": reverse,
        "plans": plans,
        "trials": rows,
        "screen_seconds": seconds,
        "oracles": oracles,
        "exact_seeds": [711, 712, 713],
        "measurements": measurements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    study = json.loads(a.screen.read_text())
    assert study["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert study["torch"] == str(torch.__version__)
    assert not a.out.exists()
    front.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = compare(study, a.reverse)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
