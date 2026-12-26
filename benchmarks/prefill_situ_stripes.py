"""Two sequences per pool, 32 slots per expert. Compare full E128 snapshots."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx import _frozen_situ
from rtx._short_bank import SHORT_GATES

from . import prefill_e128 as base
from .snapshot_e128_prefill import digest

SHAPE = (2, 512)
TOKENS = 1024
plans = _frozen_situ._plans


def prior(*args):
    return tuple(p for p in plans(*args) if p.gate not in SHORT_GATES)


def source():
    h = sha256(base.source().encode())
    for p in (
        Path(__file__),
        Path("rtx/_short_bank.py"),
        Path("rtx/_frozen_situ.py"),
        Path("rtx/kernels/situ_short_bank.py"),
    ):
        h.update(p.read_bytes())
    return h.hexdigest()


def run(a):
    model, held, meta = base.restore(a.optimizer, a.snapshot)
    router = base.configure(model, True)
    reverse = a.optimizer == "muon"
    cache_signature = base.profile.ev.cache_signature
    before = cache_signature(a.cache)
    if a.reload:
        cold = json.loads(a.reload.read_bytes())
        assert (
            cold["meta"] == meta
            and cold["source"] == source()
            and cold["observations"] == before
        )
    else:
        assert not before
    a.cache.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": meta,
        "source": source(),
        "shape": SHAPE,
        "policy": asdict(base.POLICY),
        "router": router,
        "modes": {},
    }
    x = base.batches(held, SHAPE)[0, :, :-1].contiguous()
    nets = {}
    order = ("nv", "prior", "mx", "bf16")
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in reversed(order) if reverse else order:
            mode = "nv" if name == "prior" else name

            def make(mode=mode):
                return base.study.prepare(session, model, mode, a.cache)

            net, prep = base.elapsed(make)
            nets[name] = net
            base.set_pool(net, mode, TOKENS)

            def call(net=net):
                return net(x)

            # The old and new candidate sets have independent journal keys.
            # Other layer searches and training weights stay identical.
            with patch.object(
                _frozen_situ, "_plans", prior if name == "prior" else plans
            ):
                y, first = base.elapsed(call)
                z, warm = base.elapsed(call)
            assert torch.equal(y, z) and torch.isfinite(y).all()
            with patch.object(base, "SHAPES", (SHAPE,)):
                record = {
                    "plans": base.evidence(net, mode),
                    "bytes": base.memory(net),
                    "hash": base.signature(y),
                }
            if a.reload:
                old = cold["modes"][name]
                for k, value in record.items():
                    assert old[k] == json.loads(json.dumps(value)), (name, k)
            doc["modes"][name] = {
                **record,
                "prep_s": prep,
                "first_s": first,
                "warm_s": warm,
            }
            print(name, first, warm, flush=True)
        sig = cache_signature(a.cache)
        assert sig and doc["modes"]["prior"]["hash"] == doc["modes"]["nv"]["hash"]
        doc["observations"] = sig
        for new, old in zip(
            doc["modes"]["nv"]["plans"], doc["modes"]["prior"]["plans"], strict=True
        ):
            assert new["shared"] == old["shared"]
            assert old["routed"][TOKENS]["gate"] not in SHORT_GATES
        if a.reload:
            assert before == sig
            graphs = {}
            captures = {}
            for name, net in nets.items():
                graphs[name], captures[name] = base.capture(net, name, held, SHAPE)
                print("capture", name, captures[name]["loss"], flush=True)
            for k in ("hash", "loss", "accuracy", "targets"):
                assert captures["nv"][k] == captures["prior"][k], k
            times = base.profile.timed({TOKENS: graphs}, reverse)
            for name, (graph, _, out, _) in graphs.items():
                graph.replay()
                assert base.signature(out) == captures[name]["hash"]
            assert sig == cache_signature(a.cache)
            doc.update(
                captures=captures,
                timings=times,
                orders=base.profile.ORDERS,
                replays=base.profile.REPS,
                paired=[base.paired(row, reverse) for row in times],
            )
            base.study.verify_mx(
                model,
                nets["mx"],
                held,
                shapes=(SHAPE,),
                inputs=lambda ids, shape: base.batches(ids, shape)[
                    0, :, :-1
                ].contiguous(),
            )
        assert digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    for arg in ("snapshot", "cache", "out", "--reload"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
