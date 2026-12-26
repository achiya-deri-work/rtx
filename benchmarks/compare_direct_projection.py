"""Paired full-training projections with direct BF16 columns and equal search counts."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_direct_projection import direct_projection
from rtx.fp8 import MXFP8Problem

from .compare_eden_forward_save import SHAPES
from .compare_eden_pack import paired, validate
from .compare_situ_mx import capture, screen
from .eden_forward_save import project
from .tune_eden_projection import plan


def run(idx, reverse, parallel=False):
    shape = SHAPES[idx]
    m, d, n = shape
    torch.manual_seed(732)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(a).bfloat16()
        for s, a in [((m, d), 1.0), ((n, d), 0.02), ((m, n), 0.01)]
    ]
    args = (x.requires_grad_(), w.requires_grad_())
    problem = MXFP8Problem(m, n, d)
    # Limit the new method to four trials. Choose by total step time.
    arms = {}
    cfg = {}
    for j in range(4):
        arms[f"mx{j}"], cfg[f"mx{j}"] = plan("mx", j, problem)
        arms[f"base{j}"], cfg[f"base{j}"] = plan("nv", j, problem, peaks=True)
        tile = "projection_wide" if j >= 2 else "plain"
        c = {
            "prepack": False,
            "fwd": tile,
            "dx": tile if n == d == 768 else "plain",
            "dw": ("64x64", "64x128")[j % 2],
        }
        if parallel:
            arms[f"base{j}"] = partial(direct_projection, **c)
            cfg[f"base{j}"] = c
            c = {**c, "parallel": "dw_first"}
        arms[f"nv{j}"] = partial(direct_projection, **c)
        cfg[f"nv{j}"] = c
    arms["ref"] = project
    graphs = {}
    for key in reversed(arms) if reverse else arms:
        torch.compiler.reset()
        graphs[key] = capture(arms[key], args, y)
    for key, graph in graphs.items():
        if key.startswith("nv") or (parallel and key.startswith("base")):
            validate(graphs["ref"], graph, x, w, y)
    ref = (x.float() @ w.float().T, y.float() @ w.float(), y.float().T @ x.float())
    trials = {k: {"config": cfg.get(k), "ms": []} for k in graphs}
    for k in [*graphs, *reversed(graphs)]:
        torch.manual_seed(327)
        ms, e = screen(graphs[k], ref)
        trials[k]["ms"].append(ms)
        trials[k]["scores"] = e
    selected = {
        a: min(
            (a + str(j) for j in range(4)),
            key=lambda k: median(t[2] for t in trials[k]["ms"]),
        )
        for a in ("mx", "base", "nv")
    }
    print("selected", idx, selected, flush=True)
    out = {
        "shape": shape,
        "reverse": reverse,
        "nv": cfg[selected["nv"]],
        "selected": selected,
        "trials": trials,
        "checks": 3,
    }
    if parallel:
        out["baseline"] = "serial_direct"
    for ctrl in ("base", "mx") if reverse else ("mx", "base"):
        data = paired(graphs[selected[ctrl]], graphs[selected["nv"]])
        print(
            "pair",
            idx,
            ctrl,
            data["speedup"],
            [min(x) for x in zip(*data["ratios"], strict=True)],
            flush=True,
        )
        if ctrl == "mx":
            out.update(data)
        else:
            out["incumbent"] = data
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--parallel", action="store_true")
    a = p.parse_args()
    if a.path.exists():
        raise FileExistsError(a.path)
    doc = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            doc["rows"].append(run(i, a.reverse, a.parallel))
            a.path.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
