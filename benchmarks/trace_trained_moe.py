"""Identify the 128 vs 512 token latency inversion on the compiled trained E32 models."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

import rtx

from . import trained_moe_prefill as t

REPLAYS = 12


def trace(graph):
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(REPLAYS):
            graph.replay()
        torch.cuda.synchronize()
    kernels = defaultdict(list)
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            kernels[e.name].append(e.device_time_total)
    if not kernels or any(len(ts) % REPLAYS for ts in kernels.values()):
        raise ValueError("Incomplete kernel replay")
    return sorted(
        (
            {
                "name": k,
                "count": len(v) // REPLAYS,
                "median_us": median(v),
                "total_us": sum(v) / REPLAYS,
            }
            for k, v in kernels.items()
        ),
        key=lambda r: -r["total_us"],
    )


def run(a):
    prev = json.loads((t.DEST / f"prefill{a.shard}.json").read_text())
    model, ids, old = t.load(a)
    if old["meta"] != prev["meta"] or prev["source"] != t.source():
        raise ValueError("Different trajectory or model")
    sig = t.prof.ev.cache_signature(a.cache)
    if sig != prev["observations"]:
        raise ValueError("Unmatched inference tuning")
    with rtx.inference(cache_dir=a.cache, policy=t.exp.POLICY) as session:
        for mode in ("nv", "mx")[:: 1 - 2 * a.shard]:
            net = t.prepare(session, model, mode, a.cache)
            for n in (128, 512):
                dest = t.DEST / f"trace-{a.shard}-{mode}-{n}.json"
                if dest.exists():
                    raise FileExistsError(dest)
                tokens = t.setup.inputs(ids, (1, n))
                net(tokens)
                with t.patch.object(t.exp, "inputs", t.setup.inputs):
                    (graph, _x, out, _fn), info = t.prof.capture(net, ids, (1, n))
                if info["hash"] != prev["captures"][str(n)][mode]["hash"]:
                    raise ValueError("Changed graph result")
                before = t.devices.observe()
                rows = trace(graph)
                if (
                    t.exp.signature(out) != info["hash"]
                    or t.prof.ev.cache_signature(a.cache) != sig
                ):
                    raise ValueError("Changed graph or tuning")
                t.setup.write(
                    dest,
                    {
                        "model": old["meta"],
                        "mode": mode,
                        "tokens": n,
                        "hash": info["hash"],
                        "before": before,
                        "after": t.devices.observe(),
                        "replays": REPLAYS,
                        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
                        "kernels": rows,
                    },
                )
                print(
                    "TRACE",
                    mode,
                    n,
                    sum(r["total_us"] for r in rows),
                    [
                        (r["name"][:60], r["count"], round(r["total_us"]))
                        for r in rows[:6]
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    a = t.setup.args()
    a.cache = a.storage / f"prefill-cache{a.shard}"
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(a)
