"""Isolate which prepacked attention forwards change held-out E128 quality."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

import rtx
from rtx._frozen_eden import FrozenEden
from rtx._frozen_situ import FrozenSiTUMoE
from rtx.experimental_eden_layers import EdenProjection

from . import prefill_e128 as base
from .eden_transfer import FlatPool, write
from .report_e128_prefill import DEST
from .snapshot_e128_prefill import digest

ROOT = DEST / "projections"
ROLES = ("qkv_proj", "out_proj")
CASES = ("nv", "last", "qkv", "o", "first", "attention", "mx")
DIRECT = ("last", "attention")
cache_signature = base.profile.ev.cache_signature


def selection(name):
    if name not in CASES:
        raise ValueError("Expected a measured projection placement")
    return [
        (i, role)
        for i in range(4)
        for role in ROLES
        if name in ("mx", "attention")
        or (name == "first" and i == 0)
        or (
            i == 3
            and (name == "last" or name == ("qkv" if role == "qkv_proj" else "o"))
        )
    ]


def signature():
    h = sha256(base.source().encode())
    h.update(Path(__file__).read_bytes())
    h.update((ROOT / "protocol.md").read_bytes())
    return h.hexdigest()


@torch.inference_mode(False)
@torch.no_grad()
def prepare(session, model, name, cache):
    chosen = selection(name)
    if name in ("nv", "mx"):
        net = base.study.prepare(session, model, name, cache)
    else:
        src = deepcopy(model)
        for i, layer in enumerate(src.layers):
            attn = layer.self_attn
            for role in ROLES:
                weight = getattr(attn, role).weight
                if (i, role) in chosen:
                    module = nn.Linear(
                        weight.shape[1],
                        weight.shape[0],
                        bias=False,
                        device="meta",
                        dtype=weight.dtype,
                    )
                    module.weight = weight
                else:
                    module = EdenProjection(weight, gradient_policy="direct")
                setattr(attn, role, module)
            layer.mlp = FlatPool(layer.mlp)
        net = session.prepare(
            src.eval(),
            config=rtx.MXFP8WeightOnlyConfig(),
            filter_fn=lambda m, n: (
                isinstance(m, nn.Linear) and n.endswith((".qkv_proj", ".out_proj"))
            ),
        )
    assert len(net.layers) == 4 and net.embed_tokens.weight is net.lm_head.weight
    assert net.embed_tokens.weight.data_ptr() != model.embed_tokens.weight.data_ptr()
    for i, layer in enumerate(net.layers):
        for role in ROLES:
            module = getattr(layer.self_attn, role)
            if (i, role) in chosen:
                assert (
                    isinstance(module, rtx.MXFP8Linear)
                    and module.weight_mode != "dynamic"
                )
            else:
                assert isinstance(module, FrozenEden)
            assert not list(module.parameters())
        if name != "mx":
            assert (
                isinstance(layer.mlp.moe, FrozenSiTUMoE)
                and layer.mlp.moe.tune_shared_input
            )
    return net


def run(opt, checkpoint, cache, out):
    i = int(opt == "muon")
    reference = DEST / f"timing{i}.json"
    old = json.loads(reference.read_bytes())
    model, held, meta = base.restore(opt, checkpoint)
    assert meta == old["meta"]
    router = base.configure(model, True)
    assert json.loads(json.dumps(router)) == old["router"]
    before = cache_signature(cache)
    assert before == old["observations"] and before
    data = {
        "meta": meta,
        "router": router,
        "source": signature(),
        "origin": sha256(reference.read_bytes()).hexdigest(),
        "observations": before,
        "policy": asdict(base.POLICY),
        "modes": {},
        "captures": {},
        "orders": base.profile.ORDERS,
        "replays": base.profile.REPS,
        "gap": 4,
    }
    nets = {}
    with rtx.inference(
        cache_dir=cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in CASES[::-1] if i else CASES:
            net, seconds = base.elapsed(
                lambda name=name: prepare(session, model, name, cache)
            )
            nets[name] = net
            calls = []
            for j, shape in enumerate(base.SHAPES):
                x = base.batches(held, shape)[0, :, :-1].contiguous()

                def apply(net=net, x=x):
                    return net(x)

                y, first = base.elapsed(apply)
                z, second = base.elapsed(apply)
                assert y.equal(z) and torch.isfinite(y).all()
                call = {
                    "shape": shape,
                    "first_s": first,
                    "second_s": second,
                    "hash": base.signature(y),
                }
                calls.append(call)
                if name in ("mx", "nv"):
                    assert call["hash"] == old["modes"][name]["calls"][j]["hash"], (
                        name,
                        shape,
                    )
                assert before == cache_signature(cache), (name, shape, "new trials")
                print("ready", name, shape, round(first, 4), flush=True)
            mode = "mx" if name == "mx" else "nv"
            plans = base.evidence(net, mode)
            assert json.loads(json.dumps(plans)) == old["modes"][mode]["plans"]
            data["modes"][name] = {
                "bytes": base.memory(net),
                "selected": selection(name),
                "prepare_s": seconds,
                "calls": calls,
                "plans": plans,
            }
        assert digest(model.state_dict().values()) == meta["weights"]
        graphs = {}
        for shape in base.SHAPES:
            n = shape[0] * shape[1]
            graphs[n] = {}
            caps = data["captures"][n] = {}
            for name, net in nets.items():
                graph, cap = base.capture(net, name, held, shape)
                graphs[n][name] = graph
                if name in ("nv", "mx"):
                    ref = old["captures"][str(n)][name]
                    for k in ("hash", "loss", "accuracy", "targets"):
                        assert cap[k] == ref[k], (name, n, k, cap[k], ref[k])
                caps[name] = cap
                print("scored", name, n, cap["loss"], cap["accuracy"], flush=True)
        assert before == cache_signature(cache)
        write(out / f"quality{i}.json", data)
        for ref in ("nv", "mx"):
            selected = (
                graphs
                if ref == "nv"
                else {
                    n: {
                        "nv": nets_by_name["mx"],
                        **{k: nets_by_name[k] for k in DIRECT},
                    }
                    for n, nets_by_name in graphs.items()
                }
            )
            rows = base.profile.timed(selected, bool(i))
            for n, group in graphs.items():
                for name, (graph, _, y, _) in group.items():
                    graph.replay()
                    assert base.signature(y) == data["captures"][n][name]["hash"]
            for row in rows:
                base.paired(row, bool(i))
            write(
                out / f"{ref}{i}.json",
                {
                    "reference": ref,
                    "quality": sha256(
                        (out / f"quality{i}.json").read_bytes()
                    ).hexdigest(),
                    "timings": rows,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("muon", "adamw"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.optimizer, args.checkpoint, args.cache, args.out)
