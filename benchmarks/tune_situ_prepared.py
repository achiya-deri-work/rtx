"""Tune optimizer-owned E128 training graphs, then replay a matched trajectory."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune import situ_prepared as tune

from . import report_situ_holdout as audit

h = audit.task
pack = h.packed
control = h.control
ROOT = h.ROOT.parent / "selection"


def sources():
    return {
        **h.sources(),
        **{
            p.name: control.signature(p)
            for p in (
                Path(__file__),
                Path(tune.__file__),
                Path(audit.__file__),
                ROOT / "protocol.md",
            )
        },
    }


def label(p):
    return p.publication + "_" + p.backward


def model(plan, a, ids):
    assert plan.backward == "panel"
    key = {"grouped": "grouped", "per_bank": "current"}[plan.publication]
    arm = pack.create(a, ids, key)
    assert isinstance(arm.opt, pack.grouped.Update) == (key == "grouped")
    return arm


def checked(arm, ref):
    h.check(arm)
    assert arm.init == ref["init"] and not arm.opt.repaired and not arm.opt.flags.any()
    assert arm.history == ref["history"]["packed"][: arm.cursor]


def compare(a, ids, plans, ref, log):
    arms = {}
    log["setup"] = {}
    for p in plans if a.opt == "adamw" else plans[::-1]:
        t = time.monotonic()
        live = torch.cuda.memory_allocated()
        arm = model(p, a, ids)
        arm.advance(100 - arm.cursor)
        checked(arm, ref)
        arms[p] = arm
        log["setup"][label(p)] = [
            time.monotonic() - t,
            torch.cuda.memory_allocated() - live,
        ]
        print("verified", label(p), arm.cursor, flush=True)
    log["equal"] = [pack.test.verify_state(*arms.values())]
    batches = []
    for stage in range(2):
        timings = {p: [[] for _ in range(4)] for p in plans}
        for i, letters in enumerate(h.job.ORDERS):
            if i:
                time.sleep(4)
            for ch in letters:
                p = plans[int((ch == "B") ^ (a.opt == "muon") ^ bool(stage))]
                arm = arms[p]
                t = time.perf_counter()
                arm.advance(16)
                timings[p][i].append((time.perf_counter() - t) * 1000 / 16)
                checked(arm, ref)
            log["equal"].append(pack.test.verify_state(*arms.values()))
            print("matched", stage, i, arm.cursor, flush=True)
        batches.append(timings)
    for name, batch in zip(("search", "confirm"), batches, strict=True):
        log[name] = {label(p): batch[p] for p in plans}
    return batches[0]


def run(opt, folder, reload, seed):
    ref = audit.load(h.ROOT / f"{opt}{seed}.json")
    audit.audit(ref, opt, seed, True)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    assert a.opt == opt and (a.seq, a.batch, a.depth, a.experts) == (512, 64, 4, 128)
    work = tune.PreparedWorkload(32768, 768, 128, opt, 4)
    src = h.arrays(seed)
    streams = {
        k: torch.as_tensor(v.astype("int64"), device="cuda") for k, v in src.items()
    }
    ids = streams.pop("train")
    log = {k: ref[k] for k in ("device", "torch", "hashes", "seed", "init", "opt")}
    log.update(sources=sources(), workload=asdict(work))

    def measure(plans):
        with pack.test.setup(opt):
            return compare(a, ids, plans, ref, log)

    before = torch.cuda.get_rng_state()
    result = tune.tune_situ_prepared(
        work,
        recipe=tune.stable_id(log["sources"]),
        output_dir=folder / opt,
        measure=None if reload else measure,
    )
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert result.evaluated_trials == (0 if reload else len(work.candidates()))
    log["selection"] = asdict(result)
    print("selection", result.config, result.evaluated_trials, flush=True)
    if reload:
        cold = audit.load(folder / f"{opt}_cold.json")["selection"]
        assert all(
            cold[k] == log["selection"][k]
            for k in ("config", "context_id", "median_ms", "winner_decision")
        )
        with pack.test.setup(opt):
            arm = model(result.config, a, ids)
            checked(arm, ref)
            log["scores"] = []
            for record in ref["records"]:
                step = record["step"]
                arm.advance(step - arm.cursor)
                checked(arm, ref)
                scores = {}
                for split in record["packed"]["scores"]:
                    score = h.measure(arm.fn, streams[split])
                    assert list(score) == record["packed"]["scores"][split]["native"]
                    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
                    scores[split] = score
                log["scores"].append(scores)
                if step % 500 == 0:
                    print("replayed", step, scores, flush=True)
            assert all(
                torch.isfinite(v).all() for v in pack.test.state.named(arm).values()
            )
            log.update(history=arm.history, repairs=arm.opt.repaired)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=audit.OPTS)
    p.add_argument("folder", type=Path)
    p.add_argument("--replay", type=int, choices=h.SEEDS)
    a = p.parse_args()
    control.settings()
    a.folder.mkdir(exist_ok=True, parents=True)
    out = a.folder / f"{a.opt}_{a.replay or 'cold'}.json"
    if out.exists():
        raise FileExistsError(out)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(a.opt, a.folder, bool(a.replay), a.replay or 721)
    with out.open("x") as f:
        json.dump(data, f, allow_nan=False)
