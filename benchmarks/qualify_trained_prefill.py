"""Cold and restarted trained-model prefill with all hidden GEMMs packed."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import prefill_e128 as base
from .prefill_short_inputs import Cycle

SHAPES = ((1, 128), (1, 512), (8, 512), (16, 512))


def signature(kind):
    h = sha256(base.source().encode())
    for p in (
        __file__,
        "rtx/_inline_situ.py",
        "rtx/kernels/situ_inline.py",
        "rtx/kernels/pingpong.py",
        "rtx/_frozen_eden.py",
        "benchmarks/prefill_short_inputs.py",
        "benchmarks/trained_eden_inference.py",
        "benchmarks/profile_trained_eden.py",
    ):
        h.update(Path(p).read_bytes())
    if kind == "dense":
        h.update(Path(__file__).with_name("dense_prefill_mx.py").read_bytes())
    return h.hexdigest()


def windows(held, shape):
    batches = base.batches(held, shape)
    count = min(len(batches), base.profile.REPS)
    if count < 2 or base.profile.REPS % count:
        raise ValueError("Expected complete replay cycles")
    rows = [
        batches[i * len(batches) // count, :, :-1].contiguous() for i in range(count)
    ]
    hashes = [base.signature(x) for x in rows]
    if len(set(hashes)) != count:
        raise ValueError("Repeated prefill input")
    return rows * (base.profile.REPS // count), hashes


def check_cycle(capture, rows):
    graph, x, out, fn = capture
    digest = sha256()
    for t in rows:
        x.copy_(t)
        graph.replay()
        torch.testing.assert_close(out, fn(t), atol=0, rtol=0)
        digest.update(base.signature(out).encode())
    return digest.hexdigest()


def measure(nets, held, moe, reverse):
    cases, keep, checks = {}, {}, {}
    for shape in SHAPES:
        n = shape[0] * shape[1]
        rows, hashes = windows(held, shape)
        rec = {"inputs": hashes, "scores": {}}
        checks[n] = rec
        cases[n] = {}
        keep[n] = {}
        for name, net in nets.items():
            graph, score = base.capture(net, name if moe else "dense", held, shape)
            score["cycle"] = check_cycle(graph, rows)
            rec["scores"][name] = score
            cases[n][name] = (Cycle(graph, rows),)
            keep[n][name] = graph
            print("checked", n, name, score["loss"], score["accuracy"], flush=True)
    samples = base.profile.timed(cases, reverse)
    for n, group in keep.items():
        for name, (graph, _, out, _) in group.items():
            assert not cases[n][name][0].index
            digest = sha256()
            for _ in range(base.profile.REPS):
                cases[n][name][0].replay()
                digest.update(base.signature(out).encode())
            assert digest.hexdigest() == checks[n]["scores"][name]["cycle"]
    return {
        "captures": checks,
        "timings": samples,
        "orders": base.profile.ORDERS,
        "replays": base.profile.REPS,
        "gap": 4,
    }


def run(a):
    moe = a.kind == "e128"
    reverse = bool(a.board)
    before = base.profile.ev.cache_signature(a.cache)
    old = json.loads(a.reload.read_text()) if a.reload else None
    if (old is None and before) or (
        old and (before != old["observations"] or old["source"] != signature(a.kind))
    ):
        raise ValueError("Expected a clean cold journal or matching restart")
    if moe:
        opt = "muon" if reverse else "adamw"
        model, held, meta = base.restore(opt, a.checkpoint)
        router = base.configure(model, True)
        make = base.study.prepare
    else:
        from . import dense_prefill_mx

        model, held, meta = dense_prefill_mx.load(a.checkpoint, a.board)
        router = None
        make = dense_prefill_mx.prepare
    print("restored", a.kind, held.shape, flush=True)
    modes, nets = {}, {}
    doc = {
        "kind": a.kind,
        "board": a.board,
        "source": signature(a.kind),
        "meta": meta,
        "router": router,
        "modes": modes,
        "policy": asdict(base.POLICY),
    }
    if old and (old["meta"] != meta or old["board"] != a.board):
        raise ValueError("Checkpoint or board changed")
    a.cache.mkdir(parents=True, exist_ok=True)
    with rtx.inference(
        cache_dir=a.cache,
        policy=base.POLICY,
        tune_inline_situ=True,
        tune_shared_input=True,
    ) as session:
        for name in base.MODES[:: -1 if reverse else 1]:
            net, prep = base.elapsed(
                lambda mode=name: make(session, model, mode, a.cache)
            )
            nets[name] = net
            row = {"prep_s": prep, "bytes": base.memory(net), "calls": {}}
            modes[name] = row
            for shape in SHAPES:
                n = shape[0] * shape[1]
                if moe:
                    base.set_pool(net, name, n)
                x = base.batches(held, shape)[0, :, :-1].contiguous()

                def call(x=x, net=net):
                    return net(x)

                torch.cuda.reset_peak_memory_stats()
                y, first = base.elapsed(call)
                start = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                z, warm = base.elapsed(call)
                peak = torch.cuda.max_memory_allocated() - start
                assert y.equal(z) and torch.isfinite(y).all()
                key = str(n)
                row["calls"][key] = {
                    "hash": base.signature(y),
                    "first_s": first,
                    "warm_s": warm,
                    "extra_bytes": peak,
                }
                if old:
                    prev = old["modes"][name]
                    assert (
                        prev["bytes"] == row["bytes"]
                        and prev["calls"][key]["hash"] == row["calls"][key]["hash"]
                    )
                print("ready", name, n, round(first, 4), flush=True)
            if moe and name == "nv":
                row["plans"] = base.plans(net)
                for p, b in zip(row["plans"], net.layers, strict=True):
                    p["shared_input"] = {
                        k[1]: v for k, v in b.mlp.moe._reuse_plans.items()
                    }
            if name == "mx":
                row["plans"] = [
                    {k: asdict(v) for k, v in b.mlp.plans.items()} for b in net.layers
                ]
            if old:
                assert old["modes"][name].get("plans") == json.loads(
                    json.dumps(row.get("plans"))
                )
        sig = base.profile.ev.cache_signature(a.cache)
        assert sig
        doc["observations"] = sig
        if old:
            assert sig == before
            doc.update(measure(nets, held, moe, reverse))
            assert sig == base.profile.ev.cache_signature(a.cache)
            doc["cold_hash"] = sha256(a.reload.read_bytes()).hexdigest()
    base.study.setup.write(a.out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("e128", "dense"))
    p.add_argument("board", type=int, choices=(0, 1))
    for arg in ("checkpoint", "cache", "out", "--reload"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.kind == "e128":
        base.settings()
    with (
        nullcontext() if a.kind == "e128" else base.study.exp.snap.saved.recipe(),
        torch.cuda.stream(torch.cuda.Stream()),
        torch.no_grad(),
    ):
        run(a)
