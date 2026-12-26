"""Cold search, exact hit, shape transfer and independent projection replays."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection
from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import validate
from .compare_projection_retention import compare
from .compare_situ_mx import capture, measure, speed
from .tune_eden_projection import plan


def search(cache, rows, trials):
    torch.manual_seed(712)
    x = torch.randn(rows, 512, device="cuda").bfloat16()
    w = (torch.randn(512, 512, device="cuda") * 0.02).bfloat16()
    state = torch.cuda.get_rng_state()

    def tune():
        return tune_direct_projection(
            x,
            w,
            prepack=False,
            objective="forward",
            max_trials=trials,
            output_dir=cache,
            time_budget_s=180,
            pipeline_search=True,
            progress=print,
        )

    winner = tune()
    start = perf_counter()
    hot = tune()
    hot_ms = (perf_counter() - start) * 1000
    assert hot.evaluated_trials == 0 and hot.config == winner.config
    assert torch.equal(state, torch.cuda.get_rng_state())
    records = []
    for line in (cache / "observations.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["context_id"] != winner.context_id:
            continue
        o = r["outcome"]
        records.append(
            {
                "fwd": r["config"]["fwd"],
                "elapsed_s": r["elapsed_s"],
                "compile_ms": o["compile_ms"],
                "status": o["status"],
                "us": None if o["median_ms"] is None else o["median_ms"] * 1000,
                "samples_ms": o["timings_ms"],
                "strategy": r["strategy"],
                "parent": r["parent_config_id"] or r["metadata"].get("parent"),
                "reason": r["metadata"].get("reason", r["strategy"]),
                "id": r["config_id"],
            }
        )
    print("winner", rows, hot.config.fwd, hot.median_ms * 1000, hot_ms, flush=True)
    return {
        "rows": rows,
        "hot_ms": hot_ms,
        "winner": hot.config.fwd,
        "us": hot.median_ms * 1000,
        "trials": records,
    }


def run(cache, reverse, budget):
    row = search(cache, 4096, budget)
    # One-wave neighbor with the same projection width.
    neighbor = search(cache, 4608, 8)
    torch.manual_seed(812)
    x, w, dy = [
        torch.randn(n, 512, device="cuda").mul_(s).bfloat16()
        for n, s in ((4096, 1.0), (512, 0.02), (4096, 0.01))
    ]
    args = x.requires_grad_(), w.requires_grad_()
    cfg = {"prepack": False, "dx": "coop_3", "dw": "64x64", "parallel": "dw_first"}
    mx, mc = plan("mx", 1, MXFP8Problem(4096, 512, 512))
    fns = {
        "mx": mx,
        "old": partial(direct_projection, **cfg, fwd="handoff_4"),
        "nv": partial(direct_projection, **cfg, fwd=row["winner"]),
    }
    graphs = {}
    for key in list(fns)[:: -1 if reverse else 1]:
        torch.compiler.reset()
        graphs[key] = capture(fns[key], args, dy)
    seeds = validate(graphs["old"], graphs["nv"], x, w, dy)
    results = {}
    for k in ("mx", "old") if reverse else ("old", "mx"):
        if k == "old":
            results[k] = compare(graphs[k], graphs["nv"], reverse)
        else:
            labels = ("nv", "mx") if reverse else ("mx", "nv")
            pair = measure(graphs, labels, 12)
            ratios, summary = speed(pair["groups"])
            results[k] = {**pair, "ratios": ratios, "speed": summary}
            print("MX / NV", summary, flush=True)
    return {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "search": row,
        "transfer": neighbor,
        "seeds": seeds,
        "backward": cfg,
        "mx": mc,
        "pairs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--budget", type=int, default=64)
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = run(a.cache or a.dest.with_suffix(".tuning"), a.reverse, a.budget)
        a.dest.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
