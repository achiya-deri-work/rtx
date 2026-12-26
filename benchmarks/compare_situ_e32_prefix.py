"""Screen the forward finalists on compiled E32 training and hold out paired updates."""

import argparse
import json
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import compare_situ_publish as pub
from . import profile_situ_e32_paths as paths
from .tune_situ_e32_forward import case, consumer, run


def candidate(idx, work, ref, option):
    def invoke(x, g, w, route, peaks, *, schedule, **kwargs):
        return run(x, g, w, route, schedule, peaks, **option["prefix"])

    with (
        patch.object(paths, "published_situ_experts", invoke),
        consumer(**option["consumer"]),
    ):
        return paths.build(idx, "transplant", work, ref, {})


def compare(entry, reverse):
    idx = entry["index"]
    shape, _ = case(idx)
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    baseline = {"reverse": idx == 0, "early_quarters": 1}
    options = {}
    cached = entry.get("selected")
    if cached is not None:
        options["reloaded"] = cached
    else:
        for name, row in (
            (
                "joint",
                next(
                    r
                    for r in entry["rows"]
                    if r["store"] == "default" and r["width"] == 4
                ),
            ),
            ("joint_store", entry["rows"][0]),
        ):
            opt = {
                "prefix": entry["prefix"],
                "consumer": {k: row[k] for k in ("store", "width", "threads")},
            }
            if opt not in options.values():
                options[name] = opt
    arms = {}
    setup = {}
    order = ["nv", *options, "mx"]
    for name in order[:: -1 if reverse else 1]:
        start = time.perf_counter()
        if name == "reloaded":
            arm = paths.build(idx, "transplant", work, ref, cached)
        elif name in options:
            arm = candidate(idx, work, ref, options[name])
        else:
            arm = paths.build(
                idx, "mx" if name == "mx" else "transplant", work, ref, baseline
            )
        arms[name] = arm
        setup[name] = time.perf_counter() - start
    initial = work[0][1:3]
    for name in options:
        for arm in arms.values():
            arm.opt.restore(initial)
        pub.check({"nv": arms["nv"], "publish": arms[name], "mx": arms["mx"]}, work)
    times = {k: [] for k in order}
    for i in range(-4, 16):
        offset = i // 2 % len(order)
        seq = order[offset:] + order[:offset]
        for key in seq[:: -1 if i % 2 else 1]:
            arms[key].opt.restore(initial)
            torch.manual_seed(771 + i)
            sample = pub.clock(arms[key], 8)
            if i >= 0:
                times[key].append(sample)
    # Prioritize forward with the E32 backward held fixed. Reject a slower
    # joint graph even if the forward observation happens to win.
    scores = {
        k: [median(row[0] for row in t), median(row[0] + row[1] for row in t)]
        for k, t in times.items()
    }
    eligible = [k for k in ["nv", *options] if scores[k][1] <= scores["nv"][1]]
    # A cache replay is a holdout: never select again on its test batch.
    winner = (
        "reloaded" if cached is not None else min(eligible, key=lambda k: scores[k][0])
    )
    print("selected", idx, winner, scores, flush=True)
    result = {
        "index": idx,
        "shape": shape,
        "baseline": baseline,
        "options": options,
        "timings_ms": times,
        "scores_ms": scores,
        "winner": winner,
        "setup_s": setup,
        "checks": {k: v.checks for k, v in arms.items()},
        "bytes": {k: v.peak for k, v in arms.items()},
    }
    orders = list(pub.ORDERS)
    if reverse:
        orders = [o.translate(str.maketrans("AB", "BA")) for o in orders]
    result["orders"] = orders
    # A rejected finalist is still compared to the anchor, separately from
    # the selected schedule's MXFP8 holdout.
    best = min(options, key=lambda k: scores[k][0])
    result["challenger"] = best
    with patch.object(pub, "ORDERS", orders):
        for key in ("nv", "mx")[:: -1 if reverse else 1]:
            pair = pub.measure(
                {key: arms[key], "publish": arms[best if key == "nv" else winner]},
                key,
                initial,
                6,
            )
            pair["fb_ratios"] = [
                median(a + b for a, b, *_ in g[key])
                / median(a + b for a, b, *_ in g["publish"])
                for g in pair["groups"]
            ]
            result[key + "_pair"] = pair
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("search", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--ids", nargs="+", type=int, choices=(0, 5), default=[0, 5])
    a = p.parse_args()
    doc = json.loads(a.search.read_text())
    assert doc["device"] == str(torch.cuda.get_device_properties(0).uuid)
    if a.out.exists():
        raise FileExistsError(a.out)
    report = {
        "device": doc["device"],
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for entry in sorted(
            doc["results"] if "results" in doc else doc["rows"],
            key=lambda r: r["index"],
        ):
            if entry["index"] not in a.ids:
                continue
            report["rows"].append(compare(entry, a.reverse))
            a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
