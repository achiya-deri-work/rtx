"""Pair the compact AdamW finish with the earlier staged writer and both controls."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import compare_situ_packed_transfer as transfer
from . import situ_adam_finish as finish
from .train_situ_router_projection import signature

base = transfer.base
ROOT = transfer.ROOT / "finish"
CONTROLS = ("mx", "dynamic", "staged")


def order(group, reverse):
    s = base.pub.ORDERS[group] if group >= 0 else "AB" * 4
    if reverse:
        s = s.translate(str.maketrans("AB", "BA"))
    index = 0
    for letter in s:
        if letter == "B":
            yield "compact"
        else:
            pos = (group + index // 2) % 3
            keys = CONTROLS[pos:] + CONTROLS[:pos]
            yield from (keys[::-1] if (index % 2) ^ reverse else keys)
            index += 1


def sources(idx):
    return {
        **transfer.hashes(idx),
        **{
            str(p.resolve().relative_to(Path.cwd())): signature(p)
            for p in (
                Path(__file__),
                Path(finish.__file__),
                Path("benchmarks/situ_muon_pack.py"),
                ROOT / "protocol.md",
            )
        },
    }


def trial(idx, reverse):
    plans = transfer.plans(idx)
    work = base.pub.inputs(transfer.CASES[idx])
    ref = base.pub.oracle(*work)
    arms = {}
    counts = {}
    original = base.grid.build

    def ascending(key, plans, work, ref, optimizer, order):
        return original(
            key,
            plans,
            work,
            ref,
            optimizer,
            "registered_forward" if order == "registered" else order,
        )

    keys = ("separate", "compact", *CONTROLS)
    for key in keys[::-1] if reverse else keys:
        print("build", idx, key, flush=True)
        rewrite = transfer.InputFirst(("routed",), share_gradient=False)
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(base.grid, "build", ascending),
            patch.object(
                base,
                "RoutedWriter",
                finish.Writer if key == "compact" else finish.RoutedWriter,
            ),
        ):
            arms[key] = base.build(
                "staged" if key == "compact" else key, plans, work, ref
            )
        counts[key] = dict(rewrite.counts)
        assert (
            rewrite.counts["routed"]
            == rewrite.counts["input_first"]
            == int(key != "mx")
        )
    base.verify(arms, work, ["staged", "compact"])
    for arm in arms.values():
        arm.opt.restore(work[0][1:3])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    groups = []
    for g in range(-1, 4):
        if g > 0:
            time.sleep(4)
        records = []
        for key in order(g, reverse):
            torch.manual_seed(5400 + g * 100 + sum(r["key"] == key for r in records))
            ms = base.pub.clock(arms[key], 6, traffic)
            records.append({"key": key, "ms": ms})
        base.equal(arms["compact"], arms["staged"])
        for key in ("compact", *CONTROLS):
            base.valid(arms[key])
        if g >= 0:
            groups.append(records)
        print(idx, g, flush=True)
    return {
        "case": idx,
        "shape": transfer.CASES[idx],
        "groups": groups,
        "counts": counts,
        "checks": {k: v.checks for k, v in arms.items()},
        "reverse": reverse,
        "sources": sources(idx),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "sweep_mib": 256,
        "updates": 6,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in transfer.CASES:
            dest = a.out / f"case{i}gpu{int(a.reverse)}.json"
            if dest.exists():
                raise FileExistsError(dest)
            result = trial(i, a.reverse)
            with dest.open("x") as f:
                json.dump(result, f, allow_nan=False)
