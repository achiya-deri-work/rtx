"""Compose warmed E128 projection and expert snapshots for prefill."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

import rtx
from rtx._frozen_situ import _check_inputs, _run

from . import prefill_e128_projections as projections
from .eden_transfer import write
from .snapshot_e128_prefill import digest

base = projections.base
ROOT = projections.DEST / "experts"
# Each character describes one block. S and R select a single branch.
LAYOUT = {
    "nv": "NNNN",
    "shared": "SSSS",
    "routed": "RRRR",
    "experts": "MMMM",
    "first": "MNNN",
    "last": "NNNM",
    "last_shared": "NNNS",
    "shared_qkv": "SSSS",
    "last_qkv": "NNNM",
    "mx": "MMMM",
}
CASES = tuple(LAYOUT)
DIRECT = ("first", "last", "shared", "routed", "shared_qkv", "last_qkv")


def signature():
    h = sha256(projections.signature().encode())
    h.update(Path(__file__).read_bytes())
    h.update((ROOT / "protocol.md").read_bytes())
    return h.hexdigest()


class Split(nn.Module):
    """Reference the selected packed operands, keeping only one router."""

    def __init__(self, nv, mx, shared_mx):
        super().__init__()
        assert len(nv.shared) == 1 and nv.routed.e == mx.routed.e == 128
        self.router = nv.router
        self.dense_mx = shared_mx
        self.shared = mx.shared if shared_mx else nv.shared[0]
        self.routed = nv.routed if shared_mx else mx.routed
        self.mx_plans = dict(mx.plans)
        self.keys = mx.keys
        self.nv_plans = dict(nv._plans)
        self.nv_dense = dict(nv._shared_plans)
        self.eval()

    def branches(self, x, ids, w, inv):
        n = x.shape[0]
        c = ids.shape[1]
        plan = self.mx_plans[n]
        bank = self.routed
        if self.dense_mx:
            y = bank(x, ids, w, inv, self.nv_plans[x.device, n, c, 0])
            z = self.shared(x, plan.gate)
        else:
            _check_inputs(x, ids, w, inv, bank.e, bank.d, bank.g.device, bank.h)
            y = _run(
                (n, bank.d, bank.e, c, inv.shape[1], bank.h),
                self.keys[c, plan.vector],
                "situ_frozen_forward",
                [x, bank.g, bank.b, ids, w, inv, bank.sg, bank.sb],
            )[0]
            z = self.shared._run(x, self.nv_dense[x.device, n])
        return y, z

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Expected frozen inference")
        flat = x.view(-1, x.shape[-1])
        y, z = self.branches(flat, *self.router(flat))
        return (y + z.float()).bfloat16().view_as(x)


def compose(nv, mx, name):
    if name in ("nv", "mx"):
        return nv if name == "nv" else mx
    memo = {}
    for i, (a, b, role) in enumerate(
        zip(nv.layers, mx.layers, LAYOUT[name], strict=True)
    ):
        if role in ("N", "M"):
            bank = a.mlp if role == "N" else b.mlp
        else:
            bank = Split(a.mlp.moe, b.mlp, role == "S")
        memo[id(a.mlp)] = bank
        for key in projections.ROLES:
            p = getattr(a.self_attn, key)
            use = i == 3 and name.endswith("_qkv") and key == "qkv_proj"
            memo[id(p)] = getattr(b.self_attn, key) if use else p
    # Copy the decoder shell. Intern the prepared modules, preserving all
    # schedules and avoiding temporary copies of the two full expert banks.
    net = deepcopy(nv, memo)
    assert net.lm_head.weight is net.embed_tokens.weight
    for a, b in zip(nv.layers, net.layers, strict=True):
        assert memo[id(a.mlp)] is b.mlp
        for key in projections.ROLES:
            assert memo[id(getattr(a.self_attn, key))] is getattr(b.self_attn, key)
    return net


def verify_banks(nets, held):
    checked = []
    for i, (nl, ml, sl, rl) in enumerate(
        zip(*(nets[k].layers for k in ("nv", "mx", "shared", "routed")), strict=True)
    ):
        nv, mx = nl.mlp.moe, ml.mlp
        assert sl.mlp.routed is nv.routed and sl.mlp.shared is mx.shared
        assert rl.mlp.routed is mx.routed and rl.mlp.shared is nv.shared[0]
        for shape in base.SHAPES:
            n = shape[0] * shape[1]
            ids = base.batches(held, shape)[i, :, :-1].contiguous()
            x = nl.input_layernorm(nets["nv"].embed_tokens(ids)).reshape(n, 768)
            route = nv.router(x)
            assert all(
                torch.equal(a, b) for a, b in zip(route, mx.router(x), strict=True)
            )
            nr, ms = sl.mlp.branches(x, *route)
            mr, ns = rl.mlp.branches(x, *route)
            key = (x.device, n, route[0].shape[1], 0)
            assert nv._reuse_plans[key]
            assert (
                (nr + ns.float())
                .bfloat16()
                .equal(
                    nv._combine(
                        x, *route, nv._plans[key], nv._shared_plans[key[:2]], True
                    )
                )
            )
            assert (
                (mr + ms.float())
                .bfloat16()
                .equal(mx.apply_plan(x, *route, mx.plans[n]))
            )
            for bank, y, z in ((sl.mlp, nr, ms), (rl.mlp, mr, ns)):
                expected = (y + z.float()).bfloat16()
                assert torch.isfinite(expected).all() and expected.equal(bank(x))
            checked.append([i, n])
    return checked


def warm(net, name, held, old):
    calls = []
    for j, shape in enumerate(base.SHAPES):
        x = base.batches(held, shape)[0, :, :-1].contiguous()

        def apply(x=x):
            return net(x)

        y, first = base.elapsed(apply)
        z, second = base.elapsed(apply)
        assert y.equal(z) and torch.isfinite(y).all()
        call = {
            "shape": shape,
            "first_s": first,
            "warm_s": second,
            "hash": base.signature(y),
        }
        calls.append(call)
        if name in ("mx", "nv"):
            assert call["hash"] == old["modes"][name]["calls"][j]["hash"]
    return calls


def run(opt, checkpoint, cache, out):
    i = int(opt == "muon")
    reference = projections.DEST / f"timing{i}.json"
    old = json.loads(reference.read_bytes())
    model, held, meta = base.restore(opt, checkpoint)
    assert meta == old["meta"]
    router = base.configure(model, True)
    assert json.loads(json.dumps(router)) == old["router"]
    before = projections.cache_signature(cache)
    assert before and before == old["observations"]
    doc = {
        "source": signature(),
        "origin": sha256(reference.read_bytes()).hexdigest(),
        "meta": meta,
        "router": router,
        "orders": base.profile.ORDERS,
        "gap": 4,
        "replays": base.profile.REPS,
        "observations": before,
        "policy": asdict(base.POLICY),
        "modes": {},
        "captures": {},
    }
    nets = {}
    with rtx.inference(
        cache_dir=cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in (("mx", "nv") if i else ("nv", "mx")) + CASES[1:-1]:

            def make(name=name):
                if name in ("mx", "nv"):
                    return projections.prepare(session, model, name, cache)
                return compose(nets["nv"], nets["mx"], name)

            net, seconds = base.elapsed(make)
            nets[name] = net
            calls = warm(net, name, held, old)
            row = {
                "layout": LAYOUT[name],
                "prepare_s": seconds,
                "bytes": base.memory(net),
                "calls": calls,
            }
            if name in ("mx", "nv"):
                row["plans"] = base.evidence(net, name)
                assert (
                    json.loads(json.dumps(row["plans"])) == old["modes"][name]["plans"]
                )
            doc["modes"][name] = row
            print("ready", name, row["bytes"], flush=True)
        assert digest(model.state_dict().values()) == meta["weights"]
        doc["checked"] = verify_banks(nets, held)
        print("verified", len(doc["checked"]), flush=True)
        assert before == projections.cache_signature(cache)
        graphs = {}
        for shape in base.SHAPES:
            n = shape[0] * shape[1]
            graphs[n] = {}
            caps = doc["captures"][n] = {}
            for name in CASES[::-1] if i else CASES:
                graph, cap = base.capture(nets[name], name, held, shape)
                graphs[n][name] = graph
                if name in ("mx", "nv"):
                    ref = old["captures"][str(n)][name]
                    for key in ("hash", "loss", "accuracy", "targets"):
                        assert cap[key] == ref[key], (name, n, key)
                caps[name] = cap
                print("scored", name, n, cap["loss"], cap["accuracy"], flush=True)
        assert before == projections.cache_signature(cache)
        write(out / f"quality{i}.json", doc)
        for ref in ("nv", "mx"):
            selected = (
                graphs
                if ref == "nv"
                else {
                    n: {"nv": group["mx"], **{k: group[k] for k in DIRECT}}
                    for n, group in graphs.items()
                }
            )
            rows = base.profile.timed(selected, bool(i))
            for n, group in graphs.items():
                for name, (g, _, y, _) in group.items():
                    g.replay()
                    assert base.signature(y) == doc["captures"][n][name]["hash"]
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
