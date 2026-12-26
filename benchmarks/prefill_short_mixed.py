"""Evaluate precision placement with the two trained short E128 snapshots."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import situ_short_bank as short
from .eden_transfer import write

base = short.base
ROOT = short.DEST / "short" / "mixed"
CANDIDATES = ("qkv", "attention", "last_qkv", "attention_last", "bf_attention")
ROLES = ("qkv_proj", "out_proj")


def source():
    h = sha256(short.source().encode())
    h.update(Path(__file__).read_bytes())
    h.update((ROOT / "protocol.md").read_bytes())
    return h.hexdigest()


def placement(name, index, role):
    if name not in CANDIDATES or index not in range(4) or role not in (*ROLES, "mlp"):
        raise ValueError("Unknown E128 placement")
    if role == "mlp":
        return "mx" if name in ("last_qkv", "attention_last") and index == 3 else "nv"
    if name == "bf_attention":
        return "bf16"
    if name in ("attention", "attention_last") or (index == 3 and role == "qkv_proj"):
        return "mx"
    return "nv"


def compose(nv, mx, bf, name):
    # Keep the warmed projection and expert modules, including the router
    # and selected schedules. Copy the tied embedding and decoder shell.
    memo = {}
    assert len(nv.layers) == len(mx.layers) == len(bf.layers) == 4
    for index, layer in enumerate(nv.layers):
        banks = {"nv": layer, "mx": mx.layers[index], "bf16": bf.layers[index]}
        for role in ROLES:
            src = banks[placement(name, index, role)]
            memo[id(getattr(layer.self_attn, role))] = getattr(src.self_attn, role)
        memo[id(layer.mlp)] = banks[placement(name, index, "mlp")].mlp
    net = deepcopy(nv, memo)
    assert net.embed_tokens.weight is net.lm_head.weight
    for layer, orig in zip(net.layers, nv.layers, strict=True):
        assert layer.mlp is memo[id(orig.mlp)]
        for role in ROLES:
            assert (
                getattr(layer.self_attn, role)
                is memo[id(getattr(orig.self_attn, role))]
            )
    return net


def references(i):
    short_record = json.loads((short.DEST / "short" / f"timing{i}.json").read_bytes())
    refs = {k: short_record for k in ("nv", "mx")}
    for group, names in (
        ("projections", ("qkv", "attention")),
        ("experts", ("last_qkv",)),
    ):
        doc = json.loads((short.DEST / group / f"quality{i}.json").read_bytes())
        assert (
            doc["meta"] == short_record["meta"]
            and doc["router"] == short_record["router"]
        )
        for name in names:
            refs[name] = doc
    return refs


def score(graph, held, shape, rec):
    replay, x, out, _ = graph

    def apply(tokens):
        x.copy_(tokens)
        replay.replay()
        return out

    batches = base.batches(held, shape)
    scores = base.profile.ev.score(apply, batches)
    for key in ("loss", "accuracy"):
        assert scores[key] == rec[key], (key, rec[key], scores[key])
    assert base.signature(apply(batches[0, :, :-1])) == rec["hash"]
    return scores["batches"]


def run(a):
    i = int(a.optimizer == "muon")
    refs = references(i)
    old = refs["nv"]
    before = short.cache_signature(a.cache)
    assert before == old["observations"] and before
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == old["meta"]
    router = base.configure(model, True)
    assert json.loads(json.dumps(router)) == old["router"]
    doc = {
        "source": source(),
        "meta": meta,
        "policy": asdict(base.POLICY),
        "router": router,
        "observations": before,
        "orders": base.profile.ORDERS,
        "gap": 4,
        "replays": base.profile.REPS,
        "modes": {},
        "captures": {},
        "timings": {},
        "telemetry": [],
    }
    names = ("nv", "mx", *CANDIDATES)
    nets = {}
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        bf = base.study.setup.prepare(session, model, "linear_bf16")
        for name in names:

            def make(name=name):
                if name in ("nv", "mx"):
                    return base.study.prepare(session, model, name, a.cache)
                return compose(nets["nv"], nets["mx"], bf, name)

            net, seconds = base.elapsed(make)
            nets[name] = net
            calls = []
            for shape in short.SHAPES:
                x = base.batches(held, shape)[0, :, :-1].contiguous()

                def apply(net=net, x=x):
                    return net(x)

                y, first = base.elapsed(apply)
                z, second = base.elapsed(apply)
                assert y.equal(z) and torch.isfinite(y).all()
                sig = base.signature(y)
                if name in refs:
                    prev = refs[name]["modes"][name]
                    assert base.memory(net) == prev["bytes"]
                    assert sig == next(
                        o["hash"] for o in prev["calls"] if o["shape"] == list(shape)
                    ), (name, shape)
                calls.append(
                    {"shape": shape, "first_s": first, "second_s": second, "hash": sig}
                )
            doc["modes"][name] = {
                "calls": calls,
                "prepare_s": seconds,
                "bytes": base.memory(net),
            }
            print("ready", name, flush=True)
        bf = None
        plans = base.plans(nets["nv"])
        for layer, plan in zip(nets["nv"].layers, plans, strict=True):
            plan["reuse"] = {k[1]: v for k, v in layer.mlp.moe._reuse_plans.items()}
        assert json.loads(json.dumps(plans)) == old["modes"]["nv"]["plans"]
        doc["plans"] = plans
        assert short.cache_signature(a.cache) == before
        graphs = {}
        for shape in short.SHAPES:
            n = shape[1]
            graphs[n] = {}
            caps = doc["captures"][n] = {}
            for name in names[::-1] if i else names:
                graph, rec = base.capture(nets[name], name, held, shape)
                if name in refs:
                    expected = refs[name]["captures"][str(n)][name]
                    for k in ("loss", "accuracy", "hash", "targets"):
                        assert rec[k] == expected[k], (name, n, k)
                rec["windows"] = score(graph, held, shape, rec)
                graphs[n][name] = graph
                caps[name] = rec
                print("scored", name, n, rec["loss"], rec["accuracy"], flush=True)
        assert before == short.cache_signature(a.cache)
        assert short.digest(model.state_dict().values()) == meta["weights"]
        doc["telemetry"].append(base.study.devices.observe())
        for control in ("nv", "mx"):
            # The timing helper uses "nv" for its A slot regardless of control.
            pairs = {
                n: {"nv": g[control], **{k: g[k] for k in CANDIDATES}}
                for n, g in graphs.items()
            }
            print("control", control, flush=True)
            rows = base.profile.timed(pairs, bool(i))
            for row in rows:
                base.paired(row, bool(i))
            doc["timings"][control] = rows
            for n, g in graphs.items():
                for name, (graph, _, y, _) in g.items():
                    graph.replay()
                    assert base.signature(y) == doc["captures"][n][name]["hash"]
            doc["telemetry"].append(base.study.devices.observe())
        assert before == short.cache_signature(a.cache)
        write(a.out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a)
