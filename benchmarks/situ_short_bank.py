"""Compare short pooled E128 prefill to previous NVFP4, MXFP8 and BF16 on HOME."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

import rtx
from rtx._frozen_situ import ForwardPlan

from . import prefill_e128 as base
from .report_e128_prefill import DEST
from .snapshot_e128_prefill import digest

SHAPES = ((1, 512), (1, 128))
cache_signature = base.profile.ev.cache_signature


def source():
    h = sha256(base.source().encode())
    for p in (
        Path(__file__),
        Path("rtx/_short_bank.py"),
        Path("rtx/kernels/situ_short_bank.py"),
        Path("rtx/_frozen_situ.py"),
    ):
        h.update(p.read_bytes())
    return h.hexdigest()


def run(a):
    i = int(a.optimizer == "muon")
    old = json.loads((DEST / f"timing{i}.json").read_bytes())
    before = cache_signature(a.cache)
    loaded = json.loads(a.reload.read_bytes()) if a.reload else None
    if loaded:
        assert loaded["source"] == source() and loaded["observations"] == before
    else:
        assert before == old["observations"] and before
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == old["meta"]
    router = base.configure(model, True)
    assert json.loads(json.dumps(router)) == old["router"]
    doc = {
        "source": source(),
        "meta": meta,
        "router": router,
        "policy": asdict(base.POLICY),
        "modes": {},
        "captures": {},
        "orders": base.profile.ORDERS,
        "replays": base.profile.REPS,
        "gap": 4,
    }
    modes = ("nv", "prior", "mx", "bf16") if loaded else ("nv",)
    nets = {}
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in modes:
            mode = "nv" if name == "prior" else name
            ref = old["modes"][mode]
            net, seconds = base.elapsed(
                lambda mode=mode: base.study.prepare(session, model, mode, a.cache)
            )
            nets[name] = net
            calls = []
            for shape in SHAPES:
                n = shape[1]
                base.set_pool(net, mode, n)
                x = base.batches(held, shape)[0, :, :-1].contiguous()
                if name == "prior":
                    for layer, p in zip(net.layers, ref["plans"], strict=True):
                        moe = layer.mlp.moe
                        key = (x.device, n, n // 32, 0)
                        moe._plans[key] = ForwardPlan(**p["routed"][str(n)])
                        moe._reuse_plans[key] = p["reuse"][str(n)]

                def apply(net=net, x=x):
                    return net(x)

                y, first = base.elapsed(apply)
                z, second = base.elapsed(apply)
                assert y.equal(z) and torch.isfinite(z).all()
                call = {
                    "shape": list(shape),
                    "first_s": first,
                    "second_s": second,
                    "hash": base.signature(y),
                }
                assert call["hash"] == next(
                    c["hash"] for c in ref["calls"] if c["shape"] == list(shape)
                ), (name, n)
                calls.append(call)
                print("ready", name, n, first, flush=True)
            plans = base.plans(net) if mode == "nv" else []
            if plans:
                for plan, layer, p in zip(plans, net.layers, ref["plans"], strict=True):
                    plan["reuse"] = {
                        k[1]: v for k, v in layer.mlp.moe._reuse_plans.items()
                    }
                    assert (
                        len(plan["routed"])
                        == len(plan["shared"])
                        == len(plan["reuse"])
                        == 2
                    )
                    for shape in SHAPES:
                        n = shape[1]
                        assert plan["shared"][n] == p["shared"][str(n)]
                print(plans[0], flush=True)
            row = {
                "calls": calls,
                "plans": plans,
                "bytes": base.memory(net),
                "prep_s": seconds,
            }
            assert row["bytes"] == ref["bytes"]
            doc["modes"][name] = row
        doc["observations"] = cache_signature(a.cache)
        if loaded:
            assert before == doc["observations"]
            assert (
                json.loads(json.dumps(doc["modes"]["nv"]["plans"]))
                == loaded["modes"]["nv"]["plans"]
            )
            assert loaded["meta"] == meta
            graphs = {}
            for shape in SHAPES:
                n = shape[1]
                graphs[n] = {}
                caps = doc["captures"][n] = {}
                for name in modes[::-1] if i else modes:
                    mode = "nv" if name == "prior" else name
                    graph, rec = base.capture(nets[name], mode, held, shape)
                    ref = old["captures"][str(n)][mode]
                    for key in ("hash", "loss", "accuracy", "targets"):
                        assert rec[key] == ref[key], (n, name, key, rec[key], ref[key])
                    graphs[n][name] = graph
                    caps[name] = rec
                    print("capture", name, n, rec["loss"], flush=True)
            doc["timings"] = base.profile.timed(graphs, bool(i))
            for row in doc["timings"]:
                base.paired(row, bool(i))
            for n, group in graphs.items():
                for name, (graph, _, y, _) in group.items():
                    graph.replay()
                    assert base.signature(y) == doc["captures"][n][name]["hash"]
            assert before == cache_signature(a.cache)
        assert digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reload", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
