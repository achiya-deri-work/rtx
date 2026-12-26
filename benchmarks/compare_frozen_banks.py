"""Paired trained E32 prefill with tuned shared SiTU and one current token pack."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import rtx
from rtx._frozen_banks import shared_input
from rtx._frozen_eden import _plans

from . import trained_moe_prefill as t
from .compare_trained_quota import configure
from .report_trained_moe_prefill import paired

# The common timing helper calls its candidate "nv". All comparisons start
# with the very same hidden weights and segmented quota policy.
MODES = ("nv", "separate", "fixed", "mx", "bf16")


class Reuse(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.bank = bank

    def forward(self, x):
        bank = self.bank
        ids, weights, inv = bank.router(x)
        key = (x.device, x.shape[0], ids.shape[1], 0)
        return shared_input(
            bank, x, ids, weights, inv, bank._plans[key], bank._shared_plans[key[:2]]
        )


def source():
    h = sha256(t.source().encode())
    for path in (
        __file__,
        "rtx/_frozen_banks.py",
        "rtx/kernels/frozen_situ.py",
        "rtx/kernels/nvfp4_moe.py",
        "rtx/autotune/frozen_situ.py",
        "benchmarks/compare_trained_quota.py",
    ):
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def plans(model):
    return [
        {
            "routed": {k[1]: asdict(p) for k, p in block.mlp.moe._plans.items()},
            "shared": {k[1]: asdict(p) for k, p in block.mlp.moe._shared_plans.items()},
        }
        for block in model.layers
    ]


def reuse_keys(rows):
    return {
        k: {"plans": v.get("plans"), "hashes": [c["hash"] for c in v["calls"]]}
        for k, v in rows.items()
    }


def run(a):
    dst = a.result
    if dst.exists():
        raise FileExistsError(dst)
    initial = json.loads(a.reload.read_text()) if a.reload else None
    old = json.loads((t.DEST / f"prefill{a.shard}.json").read_text())
    model, ids, origin = t.load(a)
    if old["meta"] != origin["meta"]:
        raise ValueError("Checkpoint changed")
    before = t.prof.ev.cache_signature(a.cache)
    if initial and (
        initial["source"] != source()
        or initial["meta"] != old["meta"]
        or initial["observations"] != before
        or initial["shard"] != a.shard
    ):
        raise ValueError("Different code, checkpoint or tuning records at reload")
    router = configure(model, True)
    nets, rows = {}, {}
    with rtx.inference(policy=t.exp.POLICY, cache_dir=a.cache) as session:
        # Tune the independent paths first. Use the same decisions in
        # every NVFP4 arm and change just the specified component.
        for mode in ("separate", "nv", "fixed", "mx", "bf16"):
            base = "nv" if mode in ("separate", "fixed") else mode
            net, prep = t.exp.elapsed(
                lambda b=base: t.prepare(session, model, b, a.cache)
            )
            nets[mode] = net
            if mode in ("nv", "fixed"):
                for block, ref in zip(net.layers, nets["separate"].layers, strict=True):
                    bank = block.mlp.moe
                    anchor = ref.mlp.moe
                    bank._plans = anchor._plans.copy()
                    bank._shared_plans = anchor._shared_plans.copy()
                    if mode == "fixed":
                        bank._shared_plans = dict.fromkeys(
                            bank._shared_plans, _plans(True, bank.shared[0].h)[0]
                        )
                    else:
                        block.mlp.moe = Reuse(bank).eval()
            calls = []
            for j, shape in enumerate(t.setup.SHAPES):
                if mode == "bf16":
                    for block in net.layers:
                        block.mlp.pool = shape[0] * shape[1]
                x = t.setup.inputs(ids, shape)
                y, first = t.exp.elapsed(lambda net=net, x=x: net(x))
                z, warm = t.exp.elapsed(lambda net=net, x=x: net(x))
                digest = t.exp.signature(y)
                ref = old["modes"][base]["calls"][j]
                if (
                    tuple(ref["shape"]) != shape
                    or digest != ref["hash"]
                    or not torch.equal(y, z)
                    or not torch.isfinite(y).all()
                ):
                    raise ValueError(("Eager output changed", mode, shape))
                calls.append(
                    {"shape": shape, "first_s": first, "warm_s": warm, "hash": digest}
                )
            rows[mode] = {"prepare_s": prep, "calls": calls, "bytes": t.exp.memory(net)}
            if mode == "separate":
                rows[mode]["plans"] = plans(net)
            elif mode == "mx":
                rows[mode]["plans"] = [
                    {n: asdict(p) for n, p in b.mlp.plans.items()} for b in net.layers
                ]
            print("ready", mode, round(prep, 3), flush=True)
        sig = t.prof.ev.cache_signature(a.cache)
        if not sig:
            raise ValueError("Missing tuning records")
        doc = {
            "source": source(),
            "shard": a.shard,
            "meta": old["meta"],
            "router": router,
            "modes": rows,
            "observations": sig,
            "policy": asdict(t.exp.POLICY),
            "torch": str(torch.__version__),
        }
        if initial is None:
            t.setup.write(dst, doc)
            return
        if sig != before or json.loads(json.dumps(reuse_keys(rows))) != reuse_keys(
            initial["modes"]
        ):
            raise ValueError("Unexpected tuning or output change on reload")
        captures, graphs = {}, {}
        with (
            patch.object(t.exp, "inputs", t.setup.inputs),
            patch.object(t.exp, "SHAPES", t.setup.SHAPES),
            patch.object(t.exp.snap.study, "STEPS", t.saved.matrix.STEPS),
        ):
            for shape in t.setup.SHAPES[:: 1 - 2 * a.shard]:
                n = shape[0] * shape[1]
                graphs[n], captures[n] = {}, {}
                for mode in MODES[:: 1 - 2 * a.shard]:
                    net = nets[mode]
                    if mode == "bf16":
                        for block in net.layers:
                            block.mlp.pool = n
                    graph, rec = t.prof.capture(net, ids, shape)
                    base = "nv" if mode in ("separate", "fixed") else mode
                    archived = old["captures"][str(n)][base]
                    if rec["hash"] != archived["hash"] or rec.get(
                        "compiled_quality"
                    ) != archived.get("compiled_quality"):
                        raise ValueError(("Compiled output changed", mode, n))
                    captures[n][mode] = rec
                    graphs[n][mode] = graph
                    print("captured", mode, n, flush=True)
        if sig != t.prof.ev.cache_signature(a.cache):
            raise ValueError("Unexpected tuning at compile")
        before = t.devices.observe()
        timed = t.prof.timed(graphs, bool(a.shard))
        after = t.devices.observe()
        for n, group in graphs.items():
            for mode, (graph, _, y, _) in group.items():
                graph.replay()
                if t.exp.signature(y) != captures[n][mode]["hash"]:
                    raise ValueError(("Replay changed", mode, n))
        doc.update(
            captures=captures,
            before=before,
            after=after,
            timings=timed,
            paired=[paired(row, bool(a.shard)) for row in timed],
            orders=t.prof.ORDERS,
            replays=t.prof.REPS,
            reload_of=sha256(a.reload.read_bytes()).hexdigest(),
        )
        t.setup.write(dst, doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--shard", required=True, type=int, choices=(0, 1))
    p.add_argument("--reload", type=Path)
    a = p.parse_args()
    a.out = t.saved.OUT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    t.devices.observe()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(a)


if __name__ == "__main__":
    main()
