"""Time gate/up dW input preparation with identical fixed H128 routes."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic
from .probe_situ_bank_table import whichtest
from .situ_forward_save import study

MODES = ["late", "late6", "both", "both6", "mixed", "mixed6", "joined", "joined6"]


def plans(idx):
    shape, _, mx = whichtest(idx)
    original = json.loads(Path("docs/nvfp4_goal/last_use/streamreg0.json").read_text())
    row = next(r for r in original if tuple(r["shape"]) == shape)
    if row["mx"] != json.loads(json.dumps(mx.to_dict())):
        raise ValueError("Different MX baseline")
    return shape, SiTUExpertSchedule(**row["nv"]), mx, row["nv"]


def run(idx, reverse, test):
    shape, nv, mx, cfg = plans(idx)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    names = ["nv", "mx", *test] if test else ["nv", *MODES]
    graphs = {}
    for key in reversed(names) if reverse else names:

        def layer(x, g, w, v, key=key):
            route = ids, v, inv
            if key in ("mx", "nv"):
                return dynamic(key, mx if key == "mx" else nv, x, g, w, route)
            return study(x, g, w, route, nv, key.removesuffix("6"), key.endswith("6"))

        torch.compiler.reset()
        graphs[key] = capture(layer, args, dy)
    rows = {k: {"us": [], "metrics": []} for k in names}
    for k in [*graphs, *reversed(graphs)]:
        torch.manual_seed(188)
        t, e = screen(graphs[k], ref)
        rows[k]["us"].append([1000 * v for v in t])
        rows[k]["metrics"].append(e)
    for key, row in rows.items():
        print(
            "screen",
            idx,
            key,
            [round(median(t), 2) for t in zip(*row["us"], strict=True)],
            [round(e[1], 5) for e in row["metrics"][0]],
            flush=True,
        )
    for seed in (725, 726, 727):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1.0, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        ref = oracle(args, ids, inv, dy)
        saved = {}
        for k in names:
            if k == "mx":
                continue
            torch.manual_seed(seed)
            f, b, y, grads = graphs[k]
            f.replay()
            b.replay()
            state = torch.cuda.get_rng_state()
            current = (y, *grads)
            if k == "nv":
                old = state
                expected = current
            else:
                assert torch.equal(old, state)
                for i in (0, 1, 3, 4):
                    assert torch.equal(current[i], expected[i]), (k, i)
                other = saved.setdefault(k.endswith("6"), current)
                assert torch.equal(current[2], other[2]), k
            error = float((current[2].float() - ref[2]).norm() / ref[2].norm())
            assert 0 < error < 0.6
            rows[k].setdefault("gate_errors", []).append(error)
    out = {
        "shape": shape,
        "reverse": reverse,
        "config": cfg,
        "mx": mx.to_dict(),
        "rows": rows,
        "paired": {},
    }
    for k in test or []:
        out["paired"][k] = {}
        for arm in ("mx", "nv") if reverse else ("nv", "mx"):
            timings = measure({"mx": graphs[arm], "nv": graphs[k]}, ("mx", "nv"), 12)
            ratios, sp = speed(timings["groups"])
            out["paired"][k][arm] = {**timings, "ratios": ratios, "speedup": sp}
            print("pair", idx, k, arm, sp, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pair", choices=MODES, nargs="+")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rows": [],
        }
        for idx in a.indices:
            doc["rows"].append(run(idx, a.reverse, a.pair))
            a.dest.write_text(json.dumps(doc, allow_nan=False, indent=2))
