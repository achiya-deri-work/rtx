"""Four fixed encoder batch sizes from one optimizer-owned E128 checkpoint."""

import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx import _routing_hard as hard
from rtx.experimental_e128 import E128Router

from . import qualify_masked_inference as study
from . import snapshot_deep_e128 as snapshot
from .trained_eden_inference import winners

base = study.base
SHAPES = ((1, 512), (8, 512), (16, 512), (64, 512))


def select_batch(net, mode, b, routers):
    for i, layer in enumerate(net.layers):
        mlp = layer.mlp.moe if mode == "nv" else layer.mlp
        if mode == "bf16":
            mlp.pool = b * 512
        assert isinstance(mlp.router, E128Router)
        key = mode, i, b
        if key not in routers:
            routers[key] = mlp.router.for_inference(b)
        mlp.router = routers[key]
        assert mlp.router.fixed_batch_shape == (b, 512)


def prepare(session, model, mode, cache):
    net = (
        study.prepare(session, model, mode, cache)
        if mode == "bf16"
        else base.study.prepare(session, model, mode, cache)
    )
    assert net.lm_head.weight is net.embed_tokens.weight
    for layer in net.layers:
        att = layer.self_attn
        assert (
            not att.causal
            and att.qk_norm.eps == 1e-6
            and att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        )
        if mode != "bf16":
            assert not list(att.qkv_proj.parameters()) and not list(
                att.out_proj.parameters()
            )
            assert all("router." in name for name, p in layer.mlp.named_parameters())
    return net


def measure(nets, held, routers, board):
    cases, checks, keep = {}, {}, {}
    for shape in SHAPES:
        b, t = shape
        n = b * t
        x, y = study.windows(held, shape)
        cases[n], checks[n], keep[n] = {}, {"scores": {}}, {}
        for mode, net in nets.items():
            select_batch(net, mode, b, routers)
            cycle, captured, info = study.capture(net, x, y)
            cases[n][mode] = (cycle,)
            hashes = info.pop("inputs")
            assert checks[n].setdefault("inputs", hashes) == hashes
            checks[n]["scores"][mode] = info
            keep[n][mode] = captured
            print("checked", n, mode, info["loss"], info["accuracy"], flush=True)
    timings = base.profile.timed(cases, bool(board))
    for n, group in cases.items():
        for mode, (cycle,) in group.items():
            assert cycle.index == 0
            h = sha256()
            for _ in cycle.rows:
                cycle.replay()
                h.update(base.signature(keep[n][mode][2]).encode())
            assert h.hexdigest() == checks[n]["scores"][mode]["cycle"]
    return {
        "timings": timings,
        "captures": checks,
        "orders": base.profile.ORDERS,
        "gap": 4,
        "replays": base.profile.REPS,
    }


def run(board, folder, stage):
    cache = folder / f"cache{board}"
    cold = folder / f"setup{board}.json"
    out = folder / f"{stage}{board}.json"
    if out.exists():
        raise FileExistsError(out)
    old = json.loads(cold.read_bytes()) if stage != "setup" else None
    prev = base.profile.ev.cache_signature(cache)
    if old:
        assert prev == old["observations"]
    else:
        assert not prev and not winners(cache)
    source = sha256(study.prefill.signature("e128").encode())
    for path in (
        __file__,
        snapshot.__file__,
        study.__file__,
        "rtx/experimental_parallel_qb.py",
        "rtx/experimental_e128.py",
        "rtx/_routing_sequence.py",
        "rtx/_routing_hard.py",
    ):
        source.update(Path(path).read_bytes())
    model, held, meta = snapshot.restore(board, folder / f"net{board}.pt")
    doc = {
        "board": board,
        "pid": os.getpid(),
        "source": source.hexdigest(),
        "meta": meta,
        "policy": json.loads(json.dumps(asdict(base.POLICY))),
        "modes": {},
    }
    if old:
        assert all(old[key] == doc[key] for key in ("board", "meta", "policy"))
        if stage == "timing":
            assert old["source"] == doc["source"]
        else:
            # Setup-only comparison against an already qualified pair.
            # Keep source fingerprints for both revisions in the report.
            timed = json.loads((folder / f"timing{board}.json").read_bytes())
            assert old["source"] == timed["source"]
            assert timed["cold_hash"] == sha256(cold.read_bytes()).hexdigest()
            doc["original_source"] = old["source"]
            doc["solver"] = stage
    cache.mkdir(exist_ok=True)
    nets, routers = {}, {}
    with rtx.inference(
        cache_dir=cache,
        policy=base.POLICY,
        tune_inline_situ=True,
        tune_shared_input=True,
    ) as session:
        for mode in base.MODES[::-1] if board else base.MODES:
            net, prep = base.elapsed(
                lambda mode=mode: prepare(session, model, mode, cache)
            )
            nets[mode] = net
            record = {"bytes": base.memory(net), "prep_s": prep, "calls": {}}
            doc["modes"][mode] = record
            for b, t in SHAPES:
                select_batch(net, mode, b, routers)
                x, _ = study.windows(held, (b, t))

                def call(net=net, x=x):
                    return net(x[0])

                y, first = base.elapsed(call)
                start = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                z, warm = base.elapsed(call)
                extra = torch.cuda.max_memory_allocated() - start
                assert y.equal(z) and torch.isfinite(y).all()
                entry = {
                    "hash": base.signature(y),
                    "first_s": first,
                    "warm_s": warm,
                    "extra_bytes": extra,
                }
                record["calls"][str(b * t)] = entry
                if old:
                    assert (
                        entry["hash"] == old["modes"][mode]["calls"][str(b * t)]["hash"]
                    )
                print("ready", mode, b * t, first, flush=True)
            record["plans"] = base.evidence(net, mode, shapes=SHAPES)
            if old:
                assert record["bytes"] == old["modes"][mode]["bytes"]
                assert (
                    json.loads(json.dumps(record["plans"]))
                    == old["modes"][mode]["plans"]
                )
        doc["observations"] = base.profile.ev.cache_signature(cache)
        doc["winners"] = json.loads(json.dumps(winners(cache)))
        assert doc["observations"] and doc["winners"]
        if old:
            assert doc["observations"] == prev and doc["winners"] == old["winners"]
            if stage == "timing":
                doc.update(measure(nets, held, routers, board))
            assert base.profile.ev.cache_signature(cache) == prev
            assert doc["winners"] == json.loads(json.dumps(winners(cache)))
            doc["cold_hash"] = sha256(cold.read_bytes()).hexdigest()
    with out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=("setup", "timing", "private", "shared"))
    a = p.parse_args()
    snapshot.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        if a.stage == "private":
            with patch.object(hard, "_inference_key", lambda *args: None):
                run(a.board, a.folder, a.stage)
        else:
            run(a.board, a.folder, a.stage)
