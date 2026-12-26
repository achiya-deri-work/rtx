"""Interleave full masked-byte training across matched precision and schedule arms."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from . import train_masked_e128 as large
from .report_e32_masked import OPTS
from .report_e32_stack import ratio
from .report_masked_e128 import ROOT

REPEATS = 32
SEED = 741
KEYS = ("mx", "fresh", "packed")


def order(keys, group, reverse):
    # Every pair sees exactly ABBABAAB, or the complement of that sequence.
    flip = bool(reverse) ^ (group in (1, 2))
    return [
        key
        for turn in range(4)
        for key in (keys[::-1] if flip ^ (turn in (1, 2)) else keys)
    ]


def paired(rows, left, right, field="wall_ms"):
    def center(group, key):
        return median(r[field] for r in rows if r["group"] == group and r["key"] == key)

    values = [center(group, left) / center(group, right) for group in range(4)]
    return {"groups": values, "speed": ratio(values)}


def interleave(keys, reverse, create, validate):
    arms, setup, rows, checks = {}, {}, [], []
    for k in keys[::-1] if reverse else keys:
        print("begin", k, flush=True)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        arms[k] = create(k)
        setup[k] = {
            "seconds": time.monotonic() - start,
            "resident": torch.cuda.memory_allocated() - before,
            "peak": torch.cuda.max_memory_allocated() - before,
        }
    assert len({r.init for r in arms.values()}) == 1

    def check():
        step = next(iter(arms.values())).cursor
        assert all(
            r.cursor == r.opt.step.item() == r.replay.count == step
            for r in arms.values()
        )
        assert all(torch.isfinite(torch.tensor(r.history)).all() for r in arms.values())
        val = validate(arms)
        checks.append({"step": step, "scores": val})
        print("checked", step, val, flush=True)

    check()
    for group in range(4):
        if group:
            time.sleep(4)
        for k in order(keys, group, reverse):
            arm = arms[k]
            start = time.perf_counter()
            gpu = arm.advance(REPEATS)
            wall = (time.perf_counter() - start) * 1000 / REPEATS
            rows.append(
                {
                    "group": group,
                    "key": k,
                    "step": arm.cursor,
                    "gpu_ms": gpu,
                    "wall_ms": wall,
                    "phase_ms": arm.phase_times[-1],
                }
            )
        check()
    pairs = {
        f"{left}_to_{right}": paired(rows, left, right)
        for i, left in enumerate(keys)
        for right in keys[i + 1 :]
    }
    print("speed", {k: round(v["speed"], 5) for k, v in pairs.items()}, flush=True)
    return {
        "setup": setup,
        "checks": checks,
        "rows": rows,
        "pairs": pairs,
        "history": {k: arm.history for k, arm in arms.items()},
    }


def e128(board):
    opt = OPTS[board]
    path = ROOT / f"{opt}{SEED}.json"
    ref = json.loads(path.read_text())
    a = large.configure(opt, SEED, REPEATS)
    ids, task = large.batches(large.audit.TOKENS, a)
    held = ids[a.steps :]
    assert task["train_bytes"] != ref["task"]["train_bytes"]
    assert large.job.digest([held]) == ref["validation"]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)

    def create(k):
        arm = (
            large.job.Arm(a, "mx", ids)
            if k == "mx"
            else large.packed.create(a, ids, "grouped" if k == "packed" else k)
        )
        large.verify_model(arm, k != "mx")
        assert arm.init == ref["init"]
        assert isinstance(arm.opt, large.packed.grouped.Update) == (k == "packed")
        large.audit.check(arm)
        return arm

    def validate(arms):
        scores = {}
        for k, arm in arms.items():
            if k != "fresh":
                label = "A" if k == "mx" else "B"
                assert arm.history == ref["history"][label][: arm.cursor], (
                    k,
                    arm.cursor,
                )
            if k == "packed":
                torch.cuda.set_rng_state(arm.rng)
                large.audit.check(arm)
                scores[k] = large.audit.measure(arm.fn, held)
            else:
                scores[k] = arm.check(held)
        assert torch.isfinite(torch.tensor(list(scores.values()))).all()
        assert torch.equal(arms["fresh"].rng, arms["packed"].rng)
        return scores

    with large.packed.test.setup(opt) as rewrite:
        result = interleave(KEYS, bool(board), create, validate)
        result["counts"] = dict(rewrite.counts)
    return {
        **result,
        "opt": opt,
        "seed": SEED,
        "device": ref["device"],
        "torch": ref["torch"],
        "init": ref["init"],
        "task": task,
        "screen": ref["screen"],
        "validation": ref["validation"],
        "data": large.job.digest([ids[: a.steps]]),
        "archive": large.control.signature(path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int, choices=(0, 1))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    large.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        large.control.write(args.out, e128(args.board))
