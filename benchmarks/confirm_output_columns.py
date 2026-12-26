"""Freeze the AdamW O dX policy and evaluate new seeds on a disjoint window."""

import gc
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_output_columns as cols

src = cols.src
trial, screen, train = src.trial, src.screen, src.train
SEEDS = (881, 882, 883)


def holdout(a):
    raw = np.load(train.DATA, mmap_mode="r")
    size = a.batch * a.seq
    start = (len(raw) // (4 * size)) * size
    stop = start + 256 * size
    assert a.steps * size <= start < stop <= len(raw) // 2 - size
    tokens = raw[start:stop].reshape(-1, a.batch, a.seq)
    ids = trial.corrupt(tokens, 23881)
    return torch.from_numpy(ids).cuda(), {
        "start": start,
        "stop": stop,
        "seed": 23881,
        "targets": 256 * a.batch * 77,
        "inputs": sha256(ids).hexdigest(),
        "raw": sha256(tokens).hexdigest(),
    }


def run(opt, seed):
    assert opt == "adamw" and seed in SEEDS
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    a.plans = json.loads(plan)
    ids, task = train.batches(train.DATA, a)
    extra, window = holdout(a)
    reverse = bool(seed % 2)
    arms = {}
    setup = {}
    counts = {}
    for k in ("mx", "s16", "prefix", "early"):
        start = time.perf_counter()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        if k == "prefix":
            arm = cols.capture(
                a, ids, {"init": arms["mx"].init, "counts": {"s16": counts}}
            )
        else:
            arm, record = trial.capture(a, "mx" if k == "mx" else "s16", ids)
            if k == "s16":
                counts = record
        arms[k] = arm
        setup[k] = {
            "seconds": time.perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated() - before,
        }
        assert arm.init == arms["mx"].init and src.tail.names(arm) == src.tail.names(
            arms["mx"]
        )
    assert arms["early"].history == arms["s16"].history
    screen.restore(arms["prefix"], screen.save(arms["s16"]))
    held = ids[1500:]
    keys = ("mx", "s16", "early")
    rows = []
    checks = []
    gc_start = time.perf_counter()
    gc.collect()
    torch.cuda.synchronize()
    gc_seconds = time.perf_counter() - gc_start
    for group in range(4):
        if group:
            time.sleep(4)
        for k in trial.timing.order(keys, group, reverse):
            arm = arms["prefix" if group == 0 and k == "early" else k]
            count = src.LENGTHS[sum(r["key"] == k for r in rows)]
            start = time.perf_counter()
            gpu = arm.advance(count)
            wall = (time.perf_counter() - start) * 1000 / count
            rows.append(
                {
                    "key": k,
                    "group": group,
                    "count": count,
                    "step": arm.cursor,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "phase_ms": arm.phase_times[-1],
                }
            )
        if group == 0:
            assert arms["prefix"].cursor == 160
            train.verify(arms["prefix"], opt)
            start = time.perf_counter()
            screen.restore(arms["early"], screen.save(arms["prefix"]))
            torch.cuda.synchronize()
            handoff = time.perf_counter() - start
            assert arms["early"].check(held) == arms["prefix"].check(held)
        assert torch.equal(arms["early"].rng, arms["s16"].rng)
        for k in keys:
            train.verify(arms[k], opt)
            assert arms[k].cursor == arms["mx"].cursor
        scores = {k: arms[k].check(held) for k in keys}
        checks.append({"step": arms["mx"].cursor, "scores": scores})
        print(seed, checks[-1], flush=True)
    final = {}
    for k in keys:
        arm = arms[k]
        assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([v.isfinite().all() for v in arm.opt.state()]).all()
        native = arm.check(extra)
        common = (
            native
            if k == "mx"
            else train.common_readout(
                arms["mx"], arm, extra, {"mx": final["mx"]["native"]}
            )["publish"]
        )
        assert arm.check(extra) == native
        final[k] = {
            "native": native,
            "common": common,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
    print("final", seed, final, flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "init": arms["mx"].init,
        "data": train.job.digest(ids[:1500].split(64)),
        "task": task,
        "extra": window,
        "plans": sha256(plan).hexdigest(),
        "mode": cols.MODE,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "setup": setup,
        "handoff": handoff,
        "gc": gc_seconds,
        "rows": rows,
        "checks": checks,
        "history": {k: arms[k].history for k in keys},
        "final": final,
        "source": {
            Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                __file__,
                cols.__file__,
                cols.op.__file__,
                src.__file__,
                trial.__file__,
            )
        },
    }


if __name__ == "__main__":
    with patch.object(trial, "SEEDS", SEEDS):
        screen.main(run)
