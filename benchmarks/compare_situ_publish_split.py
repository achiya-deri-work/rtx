"""Hold out the compiled expert update for the published preparation winner."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_publish as pub
from .compare_situ_gate_pack import study
from .tune_situ_publish_split import case


def compare(row, optimizer, reverse, pressure):
    idx = row["index"]
    shape, plan = case(idx)
    assert row["schedule"] == asdict(plan) and row["shape"] == list(shape)
    mx = study.case(idx)[2]
    control = {"early_quarters": 4, "reverse": idx != 6}
    selected = row["selected"]
    plans = {"nv": plan, "mx": mx}
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    runs = {}

    def build(config):
        def invoke(x, gu, down, route, plan, peaks, joint):
            return published_situ_experts(
                x, gu, down, route, peaks, schedule=plan, **config
            )

        with patch.object(pub, "published", invoke):
            return pub.build("publish", plans, work, ref, optimizer, False)

    for key in ("nv", "publish", "mx")[:: -1 if reverse else 1]:
        torch.compiler.reset()
        torch.manual_seed(721)
        if key == "mx":
            runs[key] = pub.build(key, plans, work, ref, optimizer, False)
        else:
            runs[key] = build(control if key == "nv" else selected)
    pub.check({k: runs[k] for k in ("nv", "publish", "mx")}, work)
    result = {
        "index": idx,
        "shape": shape,
        "nv": asdict(plan),
        "mx": mx.to_dict(),
        "control": control,
        "selected": selected,
        "optimizer": optimizer,
        "capture_bytes": {k: r.peak for k, r in runs.items()},
        "checks": {k: r.checks for k, r in runs.items()},
        "summary_bytes": sum(p.nbytes for p in runs["publish"].opt.peaks),
        "repeats": 6,
    }
    orders = list(pub.ORDERS)
    if reverse:
        orders = [o.translate(str.maketrans("AB", "BA")) for o in orders]
    result["orders"] = orders
    traffic = torch.zeros(64 * 1024**2, device="cuda") if pressure else None
    result["traffic_bytes"] = traffic.nbytes if pressure else 0
    with patch.object(pub, "ORDERS", orders):
        for key in ("nv", "mx")[:: -1 if reverse else 1]:
            if key == "nv" and control == selected:
                continue
            pair = pub.measure(runs, key, work[0][1:3], 6, traffic)
            # Forward and backward share the boundary event on each replay.
            fb = [
                median(x[0] + x[1] for x in g[key])
                / median(x[0] + x[1] for x in g["publish"])
                for g in pair["groups"]
            ]
            pair["fb_ratios"] = fb
            pair["fb_speedup"] = 1 / median(1 / x for x in fb)
            result[key + "_pair"] = pair
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pressure", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    search = json.loads((a.root / "search.json").read_text())
    reload = json.loads((a.root / "reload.json").read_text())
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "rows": [],
    }
    assert all(search[k] == doc[k] == reload[k] for k in ("device", "torch"))
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            row = next(r for r in search["rows"] if r["index"] == idx)
            assert row["selected"] == next(
                r["selected"] for r in reload["rows"] if r["index"] == idx
            )
            print("PAIR", idx, row["selected"], flush=True)
            doc["rows"].append(compare(row, a.optimizer, a.reverse, a.pressure))
            a.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
