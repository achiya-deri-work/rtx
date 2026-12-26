"""Recheck trained prefill after adding the joint packed-input candidates."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import prefill_inline_inputs as replay
from .report_inline_prefill import DEST, read

study, base = replay.study, replay.base


def source():
    return sha256(replay.source().encode() + Path(__file__).read_bytes()).hexdigest()


def measure(nets, held, doc, ref, rotate, reverse):
    cases = {}
    keep = []
    for shape in study.SHAPES:
        n = shape[0] * shape[1]
        key = str(n)
        group = {}
        archive = ref["captures"][key]
        batches = base.batches(held, shape)
        selections = rotate["batches"][key]
        samples = [batches[j, :, :-1].contiguous() for j in selections["indices"]]
        assert [base.signature(x) for x in samples] == selections["hashes"]
        for name, net in reversed(nets.items()) if reverse else nets.items():
            arm = "nv" if name == "separate" else name
            if name == "nv":
                graph, score = base.capture(net, name, held, shape)
                for k in ("loss", "accuracy", "hash", "targets"):
                    assert score[k] == archive[arm][k]
                doc["scores"][key] = score
            else:
                graph = replay.rotating.capture(net, held, shape, archive[arm])
            group[name] = graph
            print("captured", n, name, flush=True)
        keep.append(group)
        checks = []
        for batch in batches:
            for arm in ("nv", "separate"):
                g, x, _, _ = group[arm]
                x.copy_(batch[:, :-1])
                g.replay()
            checks.append((group["nv"][2] == group["separate"][2]).all())
        assert torch.stack(checks).all()
        doc["scores"][key]["equal_batches"] = len(checks)
        for i in range(4):
            cases[f"{n}-{i}"] = {
                name: (replay.rotating.Cycle(g, samples[16 * i : 16 * (i + 1)]),)
                for name, g in group.items()
            }
    doc["telemetry"] = [base.study.devices.observe()]
    doc["timings"] = base.profile.timed(cases, reverse)
    doc["telemetry"].append(base.study.devices.observe())
    for row in doc["timings"]:
        base.paired(row, reverse)
    for group in cases.values():
        assert all(c[0].index == 0 for c in group.values())
    for shape, group in zip(study.SHAPES, keep, strict=True):
        n = shape[0] * shape[1]
        for name, (g, x, y, _) in group.items():
            h = sha256()
            for idx in rotate["batches"][str(n)]["indices"]:
                x.copy_(base.batches(held, shape)[idx, :, :-1])
                g.replay()
                h.update(base.signature(y).encode())
            assert (
                h.hexdigest()
                == rotate["outputs"][str(n)]["nv" if name == "separate" else name]
            )


def run(a):
    i = int(a.optimizer == "muon")
    ref, rotate = (read(a.reference / f"{k}{i}.json") for k in ("timing", "inputs"))
    cold = read(a.reload) if a.reload else None
    before = study.signature(a.cache)
    if cold:
        assert cold["source"] == source() and before == cold["observations"]
    else:
        assert before == ref["observations"]
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == ref["meta"] == rotate["meta"]
    assert json.loads(json.dumps(base.configure(model, True))) == ref["router"]
    doc = {
        "source": source(),
        "origin": ref["source"],
        "meta": meta,
        "scores": {},
        "orders": base.profile.ORDERS,
        "gap": 4,
        "replays": base.profile.REPS,
    }
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        nv, row = study.prepare(session, model, "nv", held, a.cache)
        doc["selected"] = row
        old = ref["modes"]["nv"]
        assert row["bytes"] == old["bytes"]
        assert all(
            call["hash"] == old["calls"][n]["hash"] for n, call in row["calls"].items()
        )
        for p, q in zip(row["plans"], old["plans"], strict=True):
            assert p["routed"] == q["routed"] and p["shared"] == q["shared"]
            assert not any(q["reuse"].values())
        print("reuse", row["plans"][0]["reuse"], flush=True)
        doc["observations"] = study.signature(a.cache)
        if cold:
            assert (
                before == doc["observations"]
                and row["plans"] == cold["selected"]["plans"]
            )
            separate = deepcopy(nv)
            for layer in separate.layers:
                moe = layer.mlp.moe
                moe._reuse_plans = {k: False for k in moe._reuse_plans}
            nets = {"nv": nv, "separate": separate}
            for name in ("prior", "mx"):
                net, rec = study.prepare(session, model, name, held, a.cache)
                assert rec["plans"] == ref["modes"][name]["plans"]
                nets[name] = net
            measure(nets, held, doc, ref, rotate, bool(i))
            assert before == study.signature(a.cache)
        assert study.digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    for arg in ("checkpoint", "cache", "out", "--reload"):
        p.add_argument(arg, type=Path)
    p.add_argument("--reference", type=Path, default=DEST)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
