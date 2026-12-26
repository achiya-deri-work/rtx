"""Test the leading isolated configurations on the affected updates only."""

import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.fp8_bwd import _intern_bwd_config as op_key

from . import train_output_columns as cols
from . import tune_output_columns as tune

src = cols.src
trial, screen, train = src.trial, src.screen, src.train
PICKS = ("q1g0", "q2g3", "q4g8")


def replay(opt, seed):
    assert opt == "muon"
    old = (src.ROOT / "follow" / f"{opt}{seed}.json").read_bytes()
    previous = json.loads(old)
    ref = json.loads((screen.audit.ROOT / f"{opt}{seed}.json").read_bytes())
    screen.audit.check(ref, opt, seed)
    assert previous["device"] == str(torch.cuda.get_device_properties(0).uuid)
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    a.plans = json.loads(plan)
    assert sha256(plan).hexdigest() == ref["plans"]
    ids, task = train.batches(train.DATA, a)
    assert task == ref["task"] and train.job.digest(ids[:1500].split(64)) == ref["data"]
    arms = {k: src.make(a, ids, k, ref) for k in ("mx", "s16")}
    snapshot = screen.save(arms["s16"])
    configs = dict(tune.configs())
    for name in ("q0g0", *PICKS):
        c = configs[name]
        with patch.object(src, "_intern_bwd_config", lambda _, cfg=c: op_key(cfg)):
            arm = cols.capture(a, ids, ref)
        screen.restore(arm, snapshot)
        arms[name] = arm
    initial = {k: screen.save(arm) for k, arm in arms.items()}
    expected = {
        k: (ref["history"][k] if k in ("mx", "s16") else previous["history"]["long"])[
            :160
        ]
        for k in arms
    }
    rows = []
    for group in range(4):
        if group:
            for k, arm in arms.items():
                screen.restore(arm, initial[k])
            torch.cuda.synchronize()
            time.sleep(4)
        for k in trial.timing.order(tuple(arms), group, ref["reverse"]):
            arm = arms[k]
            start = time.perf_counter()
            gpu = arm.advance(37)
            wall = (time.perf_counter() - start) * 1000 / 37
            rows.append(
                {
                    "key": k,
                    "group": group,
                    "step": arm.cursor,
                    "count": 37,
                    "gpu_ms": gpu,
                    "wall_ms": wall,
                    "phase_ms": arm.phase_times[-1],
                }
            )
        for k, arm in arms.items():
            train.verify(arm, opt)
            assert arm.history == expected[k], k
            if k != "mx":
                assert torch.equal(arm.rng, arms["s16"].rng)
        print(seed, group, "exact", flush=True)
    return {
        "rows": rows,
        "seed": seed,
        "opt": opt,
        "device": previous["device"],
        "torch": torch.__version__,
        "control": sha256(old).hexdigest(),
        "plans": {name: op_key(configs[name]) for name in arms if name.startswith("q")},
        "history": {
            k: sha256(json.dumps(arm.history).encode()).hexdigest()
            for k, arm in arms.items()
        },
        "source": {
            Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, tune.__file__, cols.__file__, cols.op.__file__)
        },
    }


if __name__ == "__main__":
    screen.main(replay)
