"""Measure shared expert dW or ordered embedding in matched masked-byte updates."""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch

from . import situ_h128_front as front
from .trace_e32_stack import ROOT, archived_run, decoder


def compare(board, out, lookup=None):
    from paired_bench import measure

    record, args = archived_run(board, masked=True)
    shared = json.loads((ROOT.parents[2] / "masked_e32/jointdw1.json").read_text())
    assert shared["tokens"] == record["tokens"] and shared["torch"] == record["torch"]
    previous = record["stack"]["sharednv"]
    assert previous == shared["plans"]["old"]
    schedule = shared["plans"]["nv"]
    assert {
        k for k in set(previous) | set(schedule) if schedule.get(k) != previous.get(k)
    } == {"down_dw_tile", "gu_dw_tile", "joint_tile"}
    original = front.apply_schedule
    key = lookup or "publish"

    def trial(model, arm, plans, tokens, *, projection_arm=None):
        assert arm == key and plans == record["stack"]
        assert projection_arm in (None, arm)
        if lookup:
            from .masked_embedding import install

            original(model, arm, plans, tokens)
            install(model)
            return
        original(model, arm, dict(plans, sharednv=schedule), tokens)

    def execute(a, ids, *, arm_factory):
        assert record["data"] == decoder.job.digest([ids[: a.steps]])
        assert record["validation"] == decoder.job.digest([ids[a.steps :]])
        arms = {}
        setup = {}
        for label in "AB" if board == 0 else "BA":
            start = monotonic()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with patch.object(
                front, "apply_schedule", trial if label == "B" else original
            ):
                arm = arms[label] = arm_factory(a, key, ids)
            assert (
                arm.init == record["init"]
                and arm.history == record["history"][key][:12]
            )
            for layer in arm.model.layers:
                assert layer.self_attn.causal is False
                if lookup:
                    continue
                for k, v in (schedule if label == "B" else previous).items():
                    assert getattr(layer.mlp.shared_schedule, k) == v
            setup[label] = {
                "seconds": monotonic() - start,
                "peak_bytes": torch.cuda.max_memory_allocated() - before,
            }
        checks = []

        def verify():
            left, right = arms["A"], arms["B"]
            assert left.cursor == right.cursor
            assert (
                left.history == right.history == record["history"][key][: left.cursor]
            )
            assert torch.equal(left.rng, right.rng)
            decoder.job.equal(left.opt.state(), right.opt.state())
            val = [arms[k].check(ids[a.steps :]) for k in "AB"]
            assert val[0] == val[1] and torch.isfinite(torch.tensor(val)).all()
            checks.append({"steps": left.cursor, "validation": val[0]})

        verify()
        per = 32
        info = {
            k: record[k]
            for k in (
                "device",
                "opt",
                "init",
                "seed",
                "data",
                "validation",
                "screen_hash",
                "tokens",
            )
        }
        info.update(
            A="default" if lookup else previous,
            B="ordered" if lookup else schedule,
            updates_per_sample=per,
            precision=key,
        )
        timing = measure(
            lambda: arms["A"].advance(per),
            lambda: arms["B"].advance(per),
            metadata=info,
            gap=4,
            warmup=0,
            repeats=1,
        )
        assert all(arm.cursor == 524 for arm in arms.values())
        verify()
        print("verified", checks, timing["summary"], flush=True)
        return {
            "timing": timing,
            "checks": checks,
            "setup": setup,
            "phase_ms": {k: r.phase_times for k, r in arms.items()},
        }

    args.out = out
    with patch.object(decoder.job, "compare", execute):
        decoder.main(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--lookup", choices=["mx", "publish"])
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        compare(args.board, args.out, args.lookup)
