"""Measure the opted-in inline H128 search on trained E128 prefill graphs."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx

from . import prefill_e128 as base
from .report_e128_prefill import DEST
from .snapshot_e128_prefill import digest

SHAPES = ((1, 512), (1, 128), (2, 512))
signature = base.profile.ev.cache_signature


def source():
    h = sha256(base.source().encode())
    for p in (
        __file__,
        "rtx/_inline_situ.py",
        "rtx/kernels/situ_inline.py",
        "rtx/_short_bank.py",
        "rtx/kernels/situ_short_bank.py",
    ):
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def prepare(session, model, name, held, cache):
    mode = "nv" if name == "prior" else name
    session = replace(session, tune_inline_situ=name == "nv")
    net, seconds = base.elapsed(lambda: base.study.prepare(session, model, mode, cache))
    calls = {}
    for shape in SHAPES:
        n = shape[0] * shape[1]
        x = base.batches(held, shape)[0, :, :-1].contiguous()

        def call(x=x):
            return net(x)

        y, first = base.elapsed(call)
        z, warm = base.elapsed(call)
        assert y.equal(z) and torch.isfinite(y).all()
        calls[str(n)] = {"hash": base.signature(y), "first_s": first, "warm_s": warm}
        print("ready", name, n, round(first, 3), flush=True)
    if mode == "nv":
        plans = base.plans(net)
        for p, l in zip(plans, net.layers, strict=True):
            p["reuse"] = {k[1]: v for k, v in l.mlp.moe._reuse_plans.items()}
            assert (
                len(p["routed"]) == len(p["shared"]) == len(p["reuse"]) == len(SHAPES)
            )
    else:
        plans = [
            {n: asdict(plan) for n, plan in layer.mlp.plans.items()}
            for layer in net.layers
        ]
    return net, {
        "prep_s": seconds,
        "calls": calls,
        "plans": json.loads(json.dumps(plans)),
        "bytes": base.memory(net),
    }


def replay(nets, held, doc, reverse):
    graphs = {}
    captures = {}
    for shape in SHAPES:
        n = shape[0] * shape[1]
        group = graphs[n] = {}
        found = captures[n] = {}
        for name, net in nets.items():
            graph, rec = base.capture(
                net, "nv" if name == "prior" else name, held, shape
            )
            group[name] = graph
            found[name] = rec
            print("captured", name, n, rec["loss"], flush=True)
        for key in ("hash", "loss", "accuracy", "targets"):
            assert found["nv"][key] == found["prior"][key], (key, n)
        # Check every logit with changing routes across all validation batches.
        checks = []
        for batch in base.batches(held, shape):
            for arm in ("nv", "prior"):
                g, x, _, _ = group[arm]
                x.copy_(batch[:, :-1])
                g.replay()
            checks.append((group["nv"][2] == group["prior"][2]).all())
        assert torch.stack(checks).all()
        found["equal_batches"] = len(checks)
        for g, x, _, _ in group.values():
            x.copy_(base.batches(held, shape)[0, :, :-1])
    timed = base.profile.timed(graphs, reverse)
    for row in timed:
        base.paired(row, reverse)
    for n, group in graphs.items():
        for name, (g, _, y, _) in group.items():
            g.replay()
            assert base.signature(y) == captures[n][name]["hash"]
    doc.update(
        captures=captures,
        timings=timed,
        orders=base.profile.ORDERS,
        replays=base.profile.REPS,
        gap=4,
    )


def run(a):
    i = int(a.optimizer == "muon")
    old = json.loads((DEST / "short" / f"timing{i}.json").read_bytes())
    before = signature(a.cache)
    cold = json.loads(a.reload.read_bytes()) if a.reload else None
    if cold:
        assert cold["source"] == source() and cold["observations"] == before
    else:
        assert before == old["observations"] and before
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    router = base.configure(model, True)
    assert meta == old["meta"] and json.loads(json.dumps(router)) == old["router"]
    doc = {
        "meta": meta,
        "source": source(),
        "router": router,
        "policy": asdict(base.POLICY),
        "modes": {},
    }
    nets = {}
    order = ("prior", "nv", "mx")
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in reversed(order) if i else order:
            net, row = prepare(session, model, name, held, a.cache)
            nets[name] = net
            doc["modes"][name] = row
            ref = old["modes"]["nv" if name == "prior" else name]
            for c in ref["calls"]:
                assert row["calls"][str(c["shape"][1])]["hash"] == c["hash"]
            if cold:
                prior = cold["modes"][name]
                assert prior["plans"] == row["plans"] and prior["bytes"] == row["bytes"]
                assert all(
                    c["hash"] == prior["calls"][n]["hash"]
                    for n, c in row["calls"].items()
                )
        nv, other = (doc["modes"][k] for k in ("nv", "prior"))
        assert nv["bytes"] == other["bytes"]
        assert all(
            c["hash"] == other["calls"][n]["hash"] for n, c in nv["calls"].items()
        )
        for p, q in zip(nv["plans"], other["plans"], strict=True):
            assert p["shared"] == q["shared"]
        print("chosen", nv["plans"][0]["routed"], nv["plans"][0]["reuse"], flush=True)
        doc["observations"] = signature(a.cache)
        if cold:
            assert doc["observations"] == before
            replay(nets, held, doc, bool(i))
            base.study.verify_mx(
                model,
                nets["mx"],
                held,
                shapes=SHAPES,
                inputs=lambda ids, shape: base.batches(ids, shape)[
                    0, :, :-1
                ].contiguous(),
            )
            assert signature(a.cache) == before
        assert digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    for arg in ("checkpoint", "cache", "out", "--reload"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base.settings()
    # Preserve the first experiment's two sharing choices. The follow-up
    # driver imports the same setup and leaves the joint candidates enabled.
    with torch.cuda.stream(torch.cuda.Stream()), patch("rtx._inline_situ.SHARING", ()):
        run(args)
