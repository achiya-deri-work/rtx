"""Requalify a wider bidirectional dense schedule search against the frozen controls."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.autotune.situ_eden import tune_situ_eden

from . import compare_situ_mx as bench
from .compare_situ_published_model import settings
from .qualify_direct_raster import mx_plans, mx_trials
from .report_masked_dense import ROOT, SHAPES, TOKENS


def portfolio(old):
    plans = mx_plans()
    choices = [
        {"idx": idx, "f": f, "dx": dx, "dw": dw, "stream": stream}
        for idx, f, dx, dw, stream in product(
            range(3),
            ("n2", "m2", "n4"),
            ("n2", "m2", "n4"),
            ("n2", "m2", "n4"),
            ("single", "dual_stream"),
        )
    ]
    Random(741).shuffle(choices)
    for p in (old, *choices):
        if p not in plans:
            plans.append(p)
        if len(plans) == 32:
            break
    return plans


def refresh(d, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "plans.json").exists():
        raise FileExistsError(folder)
    old = json.loads((ROOT / f"d{d}" / "plans.json").read_bytes())
    assert old["torch"] == str(torch.__version__)
    doc = {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "width": d,
        "tokens": TOKENS,
    }
    torch.manual_seed(741)
    args, _, _, dy = bench.inputs((TOKENS, d, SHAPES[d][0]))
    x = args[0]
    for role, n in (("out", d), ("qkv", 3 * d), ("situ", 0)):
        start = monotonic()
        print("start", role)
        kwargs = {"max_trials": 32, "time_budget_s": 240.0, "output_dir": folder / role}
        if n:
            w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
            mx = mx_trials(x, w, plans=portfolio(old[role]["mx"]))
            best = min(mx, key=lambda r: median(r["ms"]))["config"]

            def tune(x=x, w=w, kwargs=kwargs):
                return tune_direct_projection(x, w, **kwargs)
        else:
            mx = []
            ref = bench.oracle(args, None, None, dy)
            for i in range(3):
                op, cfg = bench.candidate("dense", "mx", None, i, None, None)
                ms, scores = bench.screen(bench.capture(op, args, dy), ref)
                mx.append({"config": cfg, "ms": ms, "cosine_rel_l2": scores})
            best = min(mx, key=lambda r: r["ms"][2])["config"]

            def tune(kwargs=kwargs):
                return tune_situ_eden(
                    *args,
                    batch_draws=True,
                    rotation_size=16,
                    allow_split_k=True,
                    reuse_cached=True,
                    **kwargs,
                )

        state = torch.cuda.get_rng_state()
        result = tune()
        hot = tune()
        assert (
            torch.equal(state, torch.cuda.get_rng_state())
            and hot.config == result.config
            and hot.evaluated_trials == 0
        )
        nv = asdict(result.config)
        record = {
            "mx": best,
            "mx_trials": mx,
            "nv": nv,
            "nv_trials": result.evaluated_trials,
            "evidence": result.tuning_evidence,
            "seconds": monotonic() - start,
            "hot_trials": hot.evaluated_trials,
        }
        if not n:
            op, _ = bench.candidate("dense", "nv", nv, 0, None, None, rotation_size=16)
            record["nv_ms"], record["nv_cosine_rel_l2"] = bench.screen(
                bench.capture(op, args, dy), ref
            )
        record["trials"] = [
            {k: o[k] for k in ("config", "outcome")}
            for path in sorted((folder / role).rglob("observations.jsonl"))
            for o in map(json.loads, path.read_text().splitlines())
        ]
        print(role, best, nv, record["nv_trials"], round(record["seconds"], 2))
        doc[role] = record
        (folder / "progress.json").write_text(
            json.dumps(doc, allow_nan=False, indent=2) + "\n"
        )
    (folder / "progress.json").rename(folder / "plans.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("width", type=int, choices=SHAPES)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        refresh(a.width, a.out)
