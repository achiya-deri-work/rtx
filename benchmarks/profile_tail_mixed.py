"""Matched CUDA-graph update timings for forward-only precision changes."""

import argparse
import importlib.util
import json
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import quantiles
from unittest.mock import patch

import torch

from . import profile_tail_precision as bench
from . import tail_mixed_study as mixed

study, job = mixed.study, mixed.job
train = mixed.train
DEST = mixed.DEST / "timing"


def record(case, seed):
    if case in ("pre", "mx"):
        ref = train.s.first.policy.control(study.ROOT, case, seed)
        path = train.h.path(study.ROOT, case, seed)
    else:
        path = mixed.DEST / case / f"{seed}.json"
        ref = json.loads(path.read_text())
        train.validate(ref, train.s.first.policy.control(study.ROOT, "pre", seed), case)
    if ref["board"] != job.board():
        raise ValueError("Wrong device")
    return ref, sha256(path.read_bytes()).hexdigest()


def context(case):
    return mixed.policy(None, case) if case in mixed.CASES else nullcontext()


def timed(seed, case, paired, ids):
    path = DEST / f"{case}-{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    names = ["mx", case] if seed % 2 else [case, "mx"]
    runners = {}
    for k, arm in zip("AB", names, strict=True):
        ref = record(arm, seed)
        with (
            context(arm),
            patch.object(bench.base, "read", return_value=ref),
            patch.object(job, "optimizer", train.h.heads),
        ):
            r = bench.base.Runner(study.ROOT, "mx" if arm == "mx" else "pre", seed, ids)
            r.name = arm
            runners[k] = r
    study.match(runners["A"].ref, runners["B"].ref)
    current = None

    def prepare(label):
        nonlocal current
        if current is not None:
            current.rng = torch.cuda.get_rng_state()
        current = runners[label]
        torch.cuda.set_rng_state(current.rng)

    meta = {
        "command": sys.argv,
        "source": mixed.source(),
        "profiler": sha256(
            Path(__file__).read_bytes() + bench.fingerprint().encode()
        ).hexdigest(),
        "helper": sha256(Path(paired.__file__).read_bytes()).hexdigest(),
        "board": job.board(),
        "seed": seed,
        "A": names[0],
        "B": names[1],
        "reference": {r.name: r.identity for r in runners.values()},
        "boundary": "updates 401-496 including loss, gradients, clipping, Muon, AdamW and refresh",
    }
    rec = paired.measure(
        runners["A"].update,
        runners["B"].update,
        metadata=meta,
        gap=4,
        warmup=0,
        repeats=6,
        prepare=prepare,
        observe=bench.base.observe,
    )
    current.rng = torch.cuda.get_rng_state()
    for k, r in runners.items():
        if r.position != 496:
            raise ValueError("Incorrect replay count")
        torch.cuda.set_rng_state(r.rng)
        for _ in range(4):
            r.update()
        r.rng = torch.cuda.get_rng_state()
        with context(r.name):
            r.verify()
            vals = [v for group in rec["groups"] for v in group[k]]
            q = quantiles(vals, n=100, method="inclusive")
            rec[r.name] = {
                "state500": job.digest(r.tensors),
                "phases": bench.phases(r),
                "percentiles_ms": [q[idx] for idx in (49, 94, 98)],
            }
        print(r.name, rec[r.name]["phases"]["median"], flush=True)
    print(rec["summary"], flush=True)
    with path.open("x") as f:
        json.dump(rec, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=study.SEEDS)
    p.add_argument("cases", nargs="+", choices=["pre", *mixed.CASES])
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("paired_bench", a.helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    study.tail_grid.setup()
    train.h.tail_margins.check(study.ROOT)
    DEST.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()), study.recipe(), mixed.experiment():
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for case in a.cases:
            timed(a.seed, case, helper, ids)
