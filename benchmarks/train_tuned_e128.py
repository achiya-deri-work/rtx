"""Bind the E128 training search, compare optimizer publication and verify restart."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.autotune.situ_prepared import PreparedWorkload, tune_situ_prepared

from . import tune_e128_stack as search
from .check_deep_e128_restart import ROOT, job, read, snapshot, state


def load(opt, seed=742):
    path = ROOT / "depth8" / f"{opt}{seed}.json"
    ref = read(path)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = job.configure(opt, seed, 93)
    a.depth = 8
    ids, _ = job.batches(job.audit.TOKENS, a)
    held = ids[a.steps :]
    ids = ids[: a.steps]
    assert job.job.digest(ids.split(64)) == ref["data"]
    assert job.job.digest([held]) == ref["validation"]
    return a, ids, held, ref


def bound(a, key, folder, log):
    model = search.build(a, key)
    nv = key == "publish"
    doc = read(folder / ("nv.json" if nv else "mx.json"))
    rng = torch.cuda.get_rng_state()
    x = search.inputs().requires_grad_()
    for i, layer in enumerate(model.layers):
        for role, entry in doc.items():
            if role == "out":
                result = search.bind_out(layer.self_attn, x, folder)
                assert result.tuning_evidence["qualification_trials"] == 0
                plan = asdict(result.config)
            else:
                with torch.random.fork_rng(devices=[0]):
                    result = search.search(layer, role, x, folder)
                plan = result.config
            assert (
                result.evaluated_trials == 0 and result.context_id == entry["context"]
            )
            assert plan == entry["plan"] and result.median_ms == entry["ms"]
            log.append([i, role, result.context_id, result.evaluated_trials])
    assert torch.equal(rng, torch.cuda.get_rng_state())
    return model


def arm(a, ids, folder, mode, bindings):
    nv = mode != "mx"
    typ = job.packed.grouped.Update if mode == "grouped" else state.Update
    with (
        patch.object(job.job, "Update", typ if nv else job.job.Update),
        patch.object(job.job, "Replay", state.CheckedReplay if nv else job.job.Replay),
    ):
        trial = job.job.Arm(
            a,
            "publish" if nv else "mx",
            ids,
            model_factory=lambda args, key: bound(args, key, folder, bindings),
        )
    job.verify_model(trial, nv)
    assert trial.replay.graph is not None
    if nv:
        assert len(trial.opt.writers) == 16 and type(trial.opt) is typ
    return trial


def validate(t, ref, key):
    job.audit.check(t)
    assert t.init == ref["init"]
    if key == "B":
        assert not t.opt.repaired and not t.opt.flags.any()
    if t.history != ref["history"][key][: t.cursor]:
        idx = next(i for i, v in enumerate(t.history) if v != ref["history"][key][i])
        raise AssertionError((idx, key, t.history[idx], ref["history"][key][idx]))


def recipe(folder, ref):
    return search.stable_id(
        {
            "recipe": ref["recipe"],
            "opt": ref["opt"],
            "nv": read(folder / "nv.json"),
            "reference": ref["screen"],
            "version": 1,
        }
    )


def publication(a, ids, held, ref, folder, cold, report):
    def measure(plans):
        arms = {}
        for p in plans if a.opt == "adamw" else plans[::-1]:
            name = p.publication
            start = time.monotonic()
            log = report["bindings"][name] = []
            t = arm(a, ids, folder, name, log)
            validate(t, ref, "B")
            print("ready", name, t.cursor, time.monotonic() - start, flush=True)
            arms[p] = t
        report["bytes"] = [job.packed.test.verify_state(*arms.values())]

        def group(stage):
            data = {p: [[] for _ in range(4)] for p in plans}
            for i, order in enumerate(job.job.ORDERS):
                if i:
                    time.sleep(4)
                for ch in order:
                    p = plans[int((ch == "B") ^ (a.opt == "muon") ^ bool(stage))]
                    t = arms[p]
                    start = time.perf_counter()
                    t.advance(8)
                    data[p][i].append((time.perf_counter() - start) * 1000 / 8)
                    validate(t, ref, "B")
                report["bytes"].append(job.packed.test.verify_state(*arms.values()))
                print("matched", stage, i, t.cursor, flush=True)
            return data

        trial = group(0)
        hold = group(1)
        for name, values in [("search", trial), ("holdout", hold)]:
            report[name] = {p.publication: values[p] for p in plans}
        return trial

    work = PreparedWorkload(32768, 768, 128, a.opt, 8)
    result = tune_situ_prepared(
        work,
        recipe=recipe(folder, ref),
        output_dir=folder / "publication",
        measure=measure if cold else None,
    )
    assert result.evaluated_trials == (2 if cold else 0)
    report["selection"] = {
        "plan": asdict(result.config),
        "trials": result.evaluated_trials,
        "ms": result.median_ms,
        "context": result.context_id,
        "seconds": result.elapsed_s,
    }
    print(report["selection"], flush=True)
    return result.config.publication


def run(board, folder, stage):
    opt = job.OPTS[board]
    a, ids, held, ref = load(opt)
    log = {"opt": opt, "device": ref["device"], "seed": a.seed, "bindings": {}}
    with (
        job.packed.test.setup(opt) as rewrite,
        patch.object(job.job.Replay, "pool", torch.cuda.graph_pool_handle()),
    ):
        mode = publication(a, ids, held, ref, folder, stage == "publication", log)
        if stage != "publication":
            log["bindings"][mode] = []
            t = arm(a, ids, folder, mode, log["bindings"][mode])
            validate(t, ref, "B")
            path = folder / "state.pt"
            meta = {
                "recipe": recipe(folder, ref),
                "schedule": mode,
                "data": ref["data"],
                "seed": a.seed,
            }
            if stage == "save":
                t.advance(105 - t.cursor)
                log["checkpoint"] = state.save_boundary(path, t, meta)
            else:
                orig = read(folder / "save.json")
                for _, w in t.opt.writers:
                    w.next.mul_(0.01)
                t.advance(1)
                assert t.opt.repaired == [(13, i) for i in range(16)]
                log["checkpoint"] = orig["checkpoint"]
                state.restore_boundary(path, t, meta, log["checkpoint"])
            log["snapshots"] = [snapshot(t, held, ref)]
            t.advance(93)
            log["snapshots"].append(snapshot(t, held, ref))
            if stage == "resume":
                assert log["snapshots"] == orig["snapshots"]
        log["counts"] = dict(rewrite.counts)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["publication", "save", "resume"])
    args = p.parse_args()
    path = args.folder / (args.stage + ".json")
    if path.exists():
        raise FileExistsError(path)
    job.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        doc = run(args.board, args.folder, args.stage)
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False)
