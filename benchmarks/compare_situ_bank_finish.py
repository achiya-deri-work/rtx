"""Compare full E128 training with fresh, per-bank and grouped publication."""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import torch

from . import situ_bank_finish as grouped
from . import train_situ_packed_restart as previous

test = previous.test
control = previous.control
packed = previous.packed
job = previous.job
ROOT = packed.ROOT.parent / "banks"
KEYS = ("current", "fresh", "grouped")


def sources():
    return {
        **previous.signatures(),
        **{
            str(p.resolve().relative_to(Path.cwd())): control.signature(p)
            for p in (
                Path(__file__),
                Path(grouped.__file__),
                Path("benchmarks/situ_adam_finish.py"),
                Path("rtx/kernels/situ_eden_peaks.py"),
                ROOT / "protocol.md",
            )
        },
    }


def order(i, reverse):
    letters = job.ORDERS[i]
    if reverse:
        letters = letters.translate(str.maketrans("AB", "BA"))
    flip = (i + int(reverse)) % 2
    for letter in letters:
        if letter == "B":
            yield "grouped"
        else:
            yield from KEYS[1::-1] if flip else KEYS[:2]
            flip = 1 - flip


def create(a, ids, key):
    if key == "fresh":
        return job.Arm(a, "publish", ids)
    if key == "current":
        return test.create(a, ids)
    with patch.object(test.state, "Update", grouped.Update):
        return test.create(a, ids)


def run(opt):
    seed = 711
    files = packed.paths(opt, seed)
    refs = {k: control.study.load(files[k]) for k in ("fresh", "delayed")}
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    a.inline_phases = True
    ids = control.stream(a, seed)
    held = ids[control.LIMIT :]
    meta = {
        "opt": opt,
        "seed": seed,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "data": control.digest([ids[:3000]]),
        "validation": control.digest([held]),
    }
    assert all(all(d[k] == v for k, v in meta.items()) for d in refs.values())

    def check(arm, key):
        tag = "fresh" if key == "fresh" else "delayed"
        if tag == "delayed":
            assert not arm.opt.repaired and not arm.opt.flags.any()
        return packed.check(tag, arm, refs[tag], held)

    arms = {}
    setup = {}
    rows = []
    equal = []
    reverse = opt == "muon"
    with test.setup(opt) as rewrite:
        for key in KEYS[::-1] if reverse else KEYS:
            print("build", opt, key, flush=True)
            start = time.perf_counter()
            alloc = torch.cuda.memory_allocated()
            arm = create(a, ids, key)
            assert arm.init == refs["delayed"]["init"]
            arm.advance(100 - arm.cursor)
            setup[key] = {
                "allocated": torch.cuda.memory_allocated() - alloc,
                "native": check(arm, key),
                "seconds": time.perf_counter() - start,
            }
            arms[key] = arm
            print("ready", key, setup[key], flush=True)
        equal.append(test.verify_state(arms["current"], arms["grouped"]))
        counts = dict(rewrite.counts)
        for i in range(4):
            if i:
                time.sleep(4)
            for key in order(i, reverse):
                arm = arms[key]
                start = time.perf_counter()
                gpu = arm.advance(100)
                wall = (time.perf_counter() - start) * 10
                row = {
                    "key": key,
                    "group": i,
                    "step": arm.cursor,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "phase_ms": arm.phase_times[-1],
                    "native": check(arm, key),
                }
                rows.append(row)
                print("window", i, key, arm.cursor, round(wall, 4), flush=True)
            equal.append(test.verify_state(arms["current"], arms["grouped"]))
            assert equal[-1] == equal[0] and dict(rewrite.counts) == counts
        assert all(arm.cursor == 1700 for arm in arms.values())
    return {
        **meta,
        "init": arm.init,
        "setup": setup,
        "rows": rows,
        "equal": equal,
        "counts": counts,
        "sources": sources(),
        "controls": {k: control.signature(files[k]) for k in refs},
        "history": {k: v.history for k, v in arms.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    control.settings()
    if a.out.exists():
        raise FileExistsError(a.out)
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        control.write(a.out, run(a.opt))
