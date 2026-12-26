"""Cross E32 gradient buffers with both AdamW states and fixed gradient values."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import compare_situ_e32_tail as task
from . import profile_situ_e32_pack as profiler

base = task.base
KEYS = ("current", "candidate")


def run(reverse):
    transfer = task.trial.screen.trace.transfer
    plans = transfer.plans(0)
    work = base.pub.inputs(transfer.CASES[0])
    ref = base.pub.oracle(*work)
    initial = work[0][1:3]
    arms = task.trial.ARMS
    runs = {
        k: task.search.build(task.PLANS[0] if k == "candidate" else k, plans, work, ref)
        for k in (arms[::-1] if reverse else arms)
    }
    base.verify(
        {"separate": runs["current"], "mx": runs["mx"], "candidate": runs["candidate"]},
        work,
        ["candidate"],
    )
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    rows = {}

    def record(name, arm):
        data = profiler.trace(arm, traffic)["adamw"]
        rows[name] = data
        print(
            name,
            round(sum(r["us"] for r in data), 2),
            [(r["kernel"][:28], round(r["us"], 2)) for r in data if r["us"] > 3],
            flush=True,
        )

    for key in KEYS:
        arm = runs[key]
        arm.opt.restore(initial)
        torch.manual_seed(882)
        for _ in range(5):
            arm.replay()
        record(key, arm)
        base.valid(arm)
    base.equal(*(runs[k] for k in KEYS))
    # Fixed dW for the remainder. No forward or backward graph writes these buffers.
    placeholder = torch.cuda.CUDAGraph()
    with torch.cuda.graph(placeholder, stream=torch.cuda.current_stream()):
        traffic[:128].add_(1)
    saved = None
    for state in KEYS:
        arm = runs[state]
        for source in KEYS:
            grads = runs[source].values[2:4]
            arm.opt.restore(initial)
            arm.opt(grads)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                norm = arm.opt(grads)
            arm.opt.restore(initial)
            record(
                f"{state}/{source}",
                SimpleNamespace(graphs=(placeholder, placeholder, graph)),
            )
            base.valid(arm)
            now = [*arm.opt.state, norm]
            if saved is None:
                saved = [t.clone() for t in now]
            else:
                for x, y in zip(saved, now, strict=True):
                    assert torch.equal(
                        x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
                    )
    return {
        "rows": rows,
        "reverse": reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "sources": task.trial.sources(0),
        "tail_sources": task.sources(),
        "driver": task.signature(Path(__file__)),
        "profile": task.signature(Path(profiler.__file__)),
        "gradient_offsets": {
            k: [g.data_ptr() % (2**21) for g in runs[k].values[2:4]] for k in KEYS
        },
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
