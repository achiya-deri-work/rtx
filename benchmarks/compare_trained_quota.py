"""Compare direct and segmented quotas on held-out 128-token prefills."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import trained_moe_prefill as t

SHAPE = (1, 128)
INPUTS = 8


def configure(model, segmented):
    configs = []
    for layer in model.layers:
        router = layer.mlp.router
        original = router.config
        if not original.segmented_quotas or original.quota_threshold <= 512:
            raise ValueError("Expected direct small-pool quotas")
        if segmented:
            router.config = replace(original, quota_threshold=512)
            router._refresh_selection_spec()
        configs.append({"config": asdict(router.config), "autotune": router.autotune})
    if not configs or any(c != configs[0] for c in configs):
        raise ValueError("Heterogeneous routers")
    return configs[0]


def run(a):
    dest = t.DEST / f"quota{a.shard}.json"
    if dest.exists():
        raise FileExistsError(dest)
    prev = json.loads((t.DEST / f"prefill{a.shard}.json").read_text())
    model, ids, old = t.load(a)
    if old["meta"] != prev["meta"] or prev["source"] != t.source():
        raise ValueError("Checkpoint or implementation changed")
    sig = t.prof.ev.cache_signature(a.cache)
    if sig != prev["observations"]:
        raise ValueError("Different tuning")
    variants = ("direct", "segmented")
    configs = {}
    graphs = {}
    captures = {}
    models = {}
    with rtx.inference(cache_dir=a.cache, policy=t.exp.POLICY) as session:
        for variant in variants:
            configs[variant] = configure(model, variant == "segmented")
            print(variant, configs[variant], flush=True)
            for mode in ("nv", "mx")[:: 1 - 2 * a.shard]:
                key = f"{variant}_{mode}"
                net = t.prepare(session, model, mode, a.cache)
                models[key] = net
                net(t.setup.inputs(ids, SHAPE))
                with t.patch.object(t.exp, "inputs", t.setup.inputs):
                    graphs[key], captures[key] = t.prof.capture(net, ids, SHAPE)
                if captures[key]["hash"] != prev["captures"]["128"][mode]["hash"]:
                    raise ValueError(("Logits changed", key))
                print("CAPTURED", key, flush=True)

        def check():
            hashes = []
            for i in range(INPUTS):
                x = t.setup.inputs(ids, SHAPE, i)
                row = {"input": t.exp.signature(x)}
                for name, (graph, buf, out, _) in graphs.items():
                    buf.copy_(x)
                    graph.replay()
                    if not torch.isfinite(out).all():
                        raise ValueError("Nonfinite readout")
                    row[name] = t.exp.signature(out)
                for mode in ("nv", "mx"):
                    if row[f"direct_{mode}"] != row[f"segmented_{mode}"]:
                        raise ValueError(("Different routing result", i, mode))
                hashes.append(row)
            if len({r["input"] for r in hashes}) != INPUTS:
                raise ValueError("Repeated input")
            return hashes

        hashes = check()

        def compare(i):
            class Replay:
                def __init__(self, graph, buf, x):
                    self.graph = graph
                    self.buf = buf
                    self.x = x

                def replay(self):
                    self.buf.copy_(self.x)
                    self.graph.replay()

            def entry(key):
                graph, buf, _, _ = graphs[key]
                return (Replay(graph, buf, t.setup.inputs(ids, SHAPE, i)),)

            return {
                f"{i}-{mode}": {
                    "nv": entry("segmented_" + mode),
                    "direct": entry("direct_" + mode),
                }
                for mode in ("nv", "mx")
            } | {
                f"{i}-formats": {
                    "nv": entry("segmented_nv"),
                    "mx": entry("segmented_mx"),
                }
            }

        cases = {name: case for i in range(INPUTS) for name, case in compare(i).items()}
        before = t.devices.observe()
        timings = t.prof.timed(cases, bool(a.shard))
        after = t.devices.observe()
        if hashes != check() or t.prof.ev.cache_signature(a.cache) != sig:
            raise ValueError("Output or tuning changed")
        t.setup.write(
            dest,
            {
                "meta": old["meta"],
                "configs": configs,
                "captures": captures,
                "hashes": hashes,
                "before": before,
                "after": after,
                "timings": timings,
                "orders": t.prof.ORDERS,
                "replays": t.prof.REPS,
                "source": sha256(Path(__file__).read_bytes()).hexdigest(),
                "prefill": t.source(),
            },
        )


if __name__ == "__main__":
    a = t.setup.args()
    a.cache = a.storage / f"prefill-cache{a.shard}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(a)
