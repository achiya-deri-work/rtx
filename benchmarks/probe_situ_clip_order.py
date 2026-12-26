"""Compare Torch foreach norm input order on the same captured BF16 gradients."""

import argparse
import json
import time
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32_pack as task
from . import profile_situ_e32_pack as profile


def alternate(a):
    original = torch._foreach_norm

    def reverse(grads, *args, **kwargs):
        assert len(grads) == 2
        return original(list(reversed(grads)), *args, **kwargs)[::-1]

    other = copy(a)
    with patch.object(torch, "_foreach_norm", reverse):
        a.opt(a.values[2:4])
        u = torch.cuda.CUDAGraph()
        with torch.cuda.graph(u, stream=torch.cuda.current_stream()):
            other.norm = a.opt(a.values[2:4])
    other.graphs = (*a.graphs[:2], u)
    return other


def run(reverse):
    base = task.base
    transfer = task.screen.trace.transfer
    cfg = transfer.plans(0)
    work = base.pub.inputs(transfer.CASES[0])
    ref = base.pub.oracle(*work)
    runs = {}
    for k in ("separate", *(task.KEYS[::-1] if reverse else task.KEYS)):
        torch.manual_seed(708)
        runs[k] = task.build(k, cfg, work, ref)
    base.verify(runs, work, ["grouped", "compact"])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    initial = work[0][1:3]
    groups = []
    arms = {k: {"original": runs[k], "reversed": alternate(runs[k])} for k in task.KEYS}
    for i, letters in enumerate(("AB" * 4, *base.pub.ORDERS)):
        if i > 1:
            time.sleep(4)
        record = {k: {"original": [], "reversed": []} for k in task.KEYS}
        for j, letter in enumerate(letters):
            choice = ("original", "reversed")[(letter == "B") ^ reverse]
            for k in task.KEYS[:: (-1 if j % 2 else 1)]:
                a = arms[k][choice]
                a.opt.restore(initial)
                torch.manual_seed(772 + 10 * i + len(record[k][choice]))
                record[k][choice].append(base.pub.clock(a, 6, traffic))
        if i:
            groups.append(record)
    traces = {}
    for k in task.KEYS:
        traces[k] = {}
        for name, a in arms[k].items():
            a.opt.restore(initial)
            torch.manual_seed(817)
            for _ in range(12):
                a.replay()
            base.valid(a)
            now = [*a.values, a.norm, torch.cuda.get_rng_state()]
            if name == "original":
                saved = [x.clone() for x in now]
            else:
                for x, y in zip(saved, now, strict=True):
                    assert torch.equal(
                        x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
                    )
            rows = profile.trace(a, traffic)["adamw"]
            (norm,) = [r for r in rows if "LpNormFunctor" in r["kernel"]]
            traces[k][name] = norm
            print(k, name, norm["us"], flush=True)
    return {
        "sources": task.sources(0),
        "driver": task.tuned.signature(Path(__file__)),
        "profile": task.tuned.signature(Path(profile.__file__)),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "groups": groups,
        "reverse": reverse,
        "traces": traces,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
