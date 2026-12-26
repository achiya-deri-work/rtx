"""Hold-out comparison of exact E32 backward changes against both controls."""

import argparse
import json
import time
from pathlib import Path

import torch

from . import screen_situ_e32 as screen
from .train_situ_router_projection import signature

base = screen.base
ROOT = screen.trace.ROOT
PLAN = "tile+all+seed+hidden1"
ARMS = ("current", "mx", "candidate")


def sources(idx):
    files = [
        Path("benchmarks") / f"{s}.py"
        for s in (
            "compare_situ_e32",
            "screen_situ_e32",
            "situ_e32_gemm",
            "situ_e32_overlap",
            "situ_e32_seed",
            "situ_slot_dy",
            "situ_axis_pairs",
            "situ_partner_rng",
            "profile_situ_e32",
        )
    ]
    files.extend(
        (
            ROOT / "protocol.md",
            Path("benchmarks/situ_e32_seed.cu"),
            Path("rtx/kernels/pingpong.py"),
            Path("rtx/experimental_situ_eden.py"),
            Path("rtx/experimental_situ_moe.py"),
        )
    )
    return {**screen.trace.task.sources(idx), **{str(p): signature(p) for p in files}}


def order(g, reverse):
    seq = base.pub.ORDERS[g] if g >= 0 else "AB" * 4
    if reverse:
        seq = seq.translate(str.maketrans("AB", "BA"))
    swap = (g + int(reverse)) % 2
    for letter in seq:
        if letter == "A":
            yield from (ARMS[1::-1] if swap else ARMS[:2])
            swap ^= 1
        else:
            yield "candidate"


def run(idx, reverse):
    shape = screen.trace.transfer.CASES[idx]
    plans = screen.trace.transfer.plans(idx)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    runs = {}
    setup = {}
    for k in ARMS[::-1] if reverse else ARMS:
        start = time.monotonic()
        runs[k] = screen.build(PLAN if k == "candidate" else k, plans, work, ref)
        setup[k] = time.monotonic() - start
    base.verify(
        {"separate": runs["current"], "mx": runs["mx"], "candidate": runs["candidate"]},
        work,
        ["candidate"],
    )
    for arm in runs.values():
        arm.opt.restore(work[0][1:3])
    groups = []
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    for g in range(-1, 4):
        if g > 0:
            time.sleep(4)
        entries = []
        for k in order(g, reverse):
            torch.manual_seed(6411 + 100 * g + sum(r["key"] == k for r in entries))
            ms = base.pub.clock(runs[k], 6, traffic)
            entries.append({"key": k, "ms": ms})
        base.equal(runs["current"], runs["candidate"])
        for arm in runs.values():
            base.valid(arm)
        if g >= 0:
            groups.append(entries)
        print(idx, g, flush=True)
    return {
        "case": idx,
        "shape": shape,
        "plan": PLAN,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "updates": 6,
        "sweep_mib": 256,
        "checks": {k: v.checks for k, v in runs.items()},
        "setup_s": setup,
        "resident": {k: v.peak for k, v in runs.items()},
        "sources": sources(idx),
        "groups": groups,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (5, 0) if a.reverse else (0, 5):
            path = a.out / f"pair{idx}gpu{int(a.reverse)}.json"
            if path.exists():
                raise FileExistsError(path)
            d = run(idx, a.reverse)
            with path.open("x") as f:
                json.dump(d, f, allow_nan=False)
