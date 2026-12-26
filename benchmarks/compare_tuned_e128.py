"""Replay the matched E128 comparison with the actual bound schedules."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_tuned_e128 as stack
from .check_deep_e128_restart import deep, job, state


def run(board, folder, seed):
    opt = job.OPTS[board]
    a, ids, held, ref = stack.load(opt, seed)
    log = {"bindings": {"publish": [], "mx": []}}
    publication = stack.publication(a, ids, held, ref, folder, False, log)
    del ids, held
    pool = torch.cuda.graph_pool_handle()
    writer = job.packed.grouped.Update if publication == "grouped" else state.Update

    class Bound(job.job.Arm):
        def __init__(self, args, key, data):
            def factory(args, key):
                return stack.bound(args, key, folder, log["bindings"][key])

            super().__init__(args, key, data, model_factory=factory)
            if key == "publish":
                assert type(self.opt) is writer
            assert self.replay.graph is not None
            self.letter = "B" if key == "publish" else "A"
            stack.validate(self, ref, self.letter)
            print("bound", key, len(log["bindings"][key]), flush=True)

        def advance(self, count):
            if self.cursor == deep.END:
                print("reached equal data", self.cursor, flush=True)
            return super().advance(count)

    def extend(data, mx, nv, rows):
        # Only the last arm owns the live generator. The regular training
        # loop verifies that state immediately after every measured window.
        with (folder / f"windows{seed}.json").open("x") as trace:
            json.dump(
                {"rows": rows, "A": mx.history, "B": nv.history}, trace, allow_nan=False
            )
        active = {"A": mx, "B": nv}[rows[-1]["arm"]]
        assert torch.equal(active.rng, torch.cuda.get_rng_state())
        for t in (mx, nv):
            assert t.history == ref["history"][t.letter][: deep.END]
        for row, old in zip(rows, ref["rows"], strict=True):
            for k in ("arm", "step", "native", "common"):
                assert row.get(k) == old.get(k), (k, row["step"])
        # finish restores each arm's own generator before its validation.
        print("verified paired histories", seed, flush=True)
        return deep.finish(data, mx, nv, rows)

    with (
        patch.object(job.job, "Arm", Bound),
        patch.object(job.packed.grouped, "Update", writer),
        patch.object(job.job.Replay, "pool", pool),
        patch.object(job.audit, "measure", deep.GraphValidation(pool)),
    ):
        result = job.run(
            opt, seed, 93, depth=8, extra_steps=deep.LIMIT - deep.END, finish=extend
        )
    for k in (
        "init",
        "params",
        "data",
        "validation",
        "device",
        "torch",
        "task",
        "orders",
        "screen",
        "equal_data",
        "mx_wide",
        "extra",
        "start_scores",
    ):
        assert result[k] == ref[k], k
    limit = min(len(result["history"]["B"]), len(ref["history"]["B"]))
    assert result["history"]["B"][:limit] == ref["history"]["B"][:limit]
    result["recipe"] = {**ref["recipe"], "B": "nvfp4_" + publication}
    result["stack"] = log
    result["archived_steps"] = limit
    result["sources"].update(
        {
            str(p): job.control.signature(p)
            for p in [
                Path("benchmarks") / name
                for name in (
                    "compare_tuned_e128.py",
                    "train_tuned_e128.py",
                    "tune_e128_stack.py",
                    "train_deep_e128.py",
                )
            ]
        }
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("seed", type=int, choices=(741, 742, 743))
    a = p.parse_args()
    path = a.folder / f"train{a.seed}.json"
    if path.exists():
        raise FileExistsError(path)
    job.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = run(a.board, a.folder, a.seed)
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False)
