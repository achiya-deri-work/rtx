"""Check both NVFP4 router recipes and summarize changes within each seed."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

from . import report_situ_h128_learning as learning
from .report_nvfp4_tail import write
from .report_situ_h128_pool import CORPUS, stream_hash
from .report_situ_h128_pool import ROOT as OLD

BASE = OLD.parent / "rotary_tiles"
STUDY = BASE / "learning"


def audit(path, opt, seed, mode):
    candidate = mode == "bf16_fp32"
    src = BASE / ("router32.json" if candidate else "tiles32.json")
    d = learning.load(path)
    ref = learning.load(src)
    assert d["reference"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert d["router_projection"] == mode
    prior = learning.load(OLD / f"e128_{opt}" / f"publish{seed}.json")
    for k in ("data", "validation", "init", "torch", "params", "tokens"):
        assert d[k] == prior[k], k
    device = prior["device"] if opt == "adamw" else ref["device"]
    assert d["device"] == device
    learning.audit(
        d,
        128,
        opt,
        seed,
        "publish",
        study=STUDY,
        pool=prior if opt == "adamw" else ref,
        time_control=not candidate,
    )
    for k, n in [("data", learning.END), ("consumed", d["step"]), ("validation", 0)]:
        assert d[k] == stream_hash(CORPUS, seed, n)
    return d


def report(root, partial=False):
    scores = []
    perf = []
    for opt in ("muon", "adamw"):
        for seed in learning.SEEDS:
            paths = [
                (root / opt / f"{mode}_{seed}.json", mode)
                for mode in ("fp32", "bf16_fp32")
            ]
            pair = [
                audit(p, opt, seed, mode)
                for p, mode in paths
                if p.exists() or not partial
            ]
            if len(pair) < 2:
                print(opt, seed, "verified", len(pair), "of 2")
                continue
            ref, trial = pair
            learning.match(ref, trial)
            for run in pair:
                perf.append(
                    {
                        "router_projection": run["router_projection"],
                        **learning.performance(run),
                    }
                )
            for basis, checks in (
                ("data", trial["fixed"][-5:]),
                ("time", trial["budget"]),
            ):
                row = {
                    "optimizer": opt,
                    "seed": seed,
                    "basis": basis,
                    "steps": mean(x["step"] for x in checks),
                }
                for readout in ("native", "bf16"):
                    for j, metric in enumerate(("loss", "accuracy")):
                        base = mean(x[readout][j] for x in ref["fixed"][-5:])
                        value = mean(x[readout][j] for x in checks)
                        row[f"{readout}_{metric}_control"] = base
                        row[f"{readout}_{metric}_candidate"] = value
                        row[f"{readout}_{metric}_delta"] = value - base
                scores.append(row)
                print(
                    opt,
                    seed,
                    basis,
                    row["native_loss_delta"],
                    row["native_accuracy_delta"],
                )
    if scores:
        write(root / ("partial.csv" if partial else "paired.csv"), scores)
    if not partial:
        write(root / "performance.csv", perf)
        summaries = []
        for opt in ("muon", "adamw"):
            for basis in ("data", "time"):
                subset = [
                    r for r in scores if (r["optimizer"], r["basis"]) == (opt, basis)
                ]
                assert tuple(r["seed"] for r in subset) == tuple(learning.SEEDS)
                averages = {
                    k: mean(r[k] for r in subset)
                    for k in subset[0]
                    if k not in ("optimizer", "basis", "seed")
                }
                summaries.append(dict(optimizer=opt, basis=basis, **averages))
        write(root / "means.csv", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=STUDY)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.root, args.partial)
