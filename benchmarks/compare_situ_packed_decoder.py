"""Fused 32K decoder updates with packed, current and full MXFP8 controls."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import live_situ_directional as old
from . import situ_packed_decoder as adapter
from . import train_situ_lag as lag

job = old.job
control = old.control
ROOT = lag.ROOT.parent / "model"
COUNT = 100


class PackedBank(job.Bank):
    forward = adapter.forward


def paths(opt, seed):
    name = f"{opt}{seed}.json"
    return {
        "delayed": lag.ROOT / name,
        "fresh": old.train.ROOT / name,
        "mx": old.train.paths(opt, seed)[0],
    }


def signatures():
    files = [
        Path(__file__),
        Path(adapter.__file__),
        Path(lag.__file__),
        ROOT / "protocol.md",
        Path("benchmarks/situ_muon_pack.py"),
        Path("benchmarks/situ_adam_pack.py"),
    ]
    return {
        **old.fingerprints(),
        **{
            str(p.resolve().relative_to(Path.cwd())): old.pair.signature(p)
            for p in files
        },
    }


def check(key, arm, ref, held):
    i = arm.cursor
    assert i % COUNT == 0 and arm.opt.step.item() == i
    if arm.history[-COUNT:] != ref["history"][i - COUNT : i]:
        for j in range(i - COUNT, i):
            if arm.history[j] != ref["history"][j]:
                raise AssertionError((key, j + 1, arm.history[j], ref["history"][j]))
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    if key == "delayed":
        telemetry = next(t for t in ref["telemetry"] if t[0] == i)
        for j, (p, bank) in enumerate(arm.opt.writers):
            assert (
                p.grad is not None
                and p.grad.is_contiguous()
                and p.grad.dtype == torch.bfloat16
            )
            assert p.untyped_storage().nbytes() == 2 and bank.model is None
            assert not bank.violation.item()
            assert bank.next.item() == telemetry[1][j]
            assert torch.equal(
                bank.outer, bank.outer.new_tensor([telemetry[2][j]]) * (1 / 1536)
            )
    _, stats = old.pair.evaluate(arm.fn, held, True)
    assert stats["score"] == ref["fixed"][i // 100 - 1]["native"], (
        key,
        i,
        stats["score"],
        ref["fixed"][i // 100 - 1]["native"],
    )
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    return stats["score"]


def sequence(group, order, reverse):
    pair = ("fresh", "mx")
    swap = (group + reverse) % 2
    for letter in order:
        if letter == "A":
            yield from (pair[::-1] if swap else pair)
            swap ^= 1
        else:
            yield "delayed"


def run(opt, seed, smoke):
    files = paths(opt, seed)
    refs = {k: control.study.load(p) for k, p in files.items()}
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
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
    for d in refs.values():
        assert all(d[k] == v for k, v in meta.items())
    reverse = opt == "muon"
    orders = [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in job.ORDERS
    ]
    vector, lanes = (8, 16) if reverse else (4, 32)
    arms = {}
    rows = []
    setup = {}
    rewrite = old.live.Matched(old.train.inline.ROLES, vector=vector, lanes=lanes)
    counts = {}
    with (
        old.fused.install(True),
        patch.object(job, "build", old.build),
        patch.object(old.live.eden_sparse, "saved_situ_experts", old.live.saved),
        patch.object(
            old.weights, "StreamingSquareWeights", old.train.kernel.Directional
        ),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        # A dedicated bank class keeps the packed graph's guards valid when
        # the ordinary classes are restored for the two other models.
        for key in (
            ("delayed", "mx", "fresh") if reverse else ("delayed", "fresh", "mx")
        ):
            before = rewrite.counts.copy()
            start = time.perf_counter()
            base = torch.cuda.memory_allocated()
            with ExitStack() as stack:
                if key == "delayed":
                    stack.enter_context(patch.object(job, "Bank", PackedBank))
                    stack.enter_context(
                        patch.object(job, "Update", adapter.PackedUpdate)
                    )
                arm = job.Arm(a, "mx" if key == "mx" else "publish", ids)
            assert arm.init == refs[key]["init"]
            arm.advance(COUNT - arm.cursor)
            used = torch.cuda.memory_allocated() - base
            score = check(key, arm, refs[key], held)
            setup[key] = {
                "time_s": time.perf_counter() - start,
                "native": score,
                "allocated": used,
            }
            counts[key] = dict(rewrite.counts - before)
            print("ready", key, setup[key], counts[key], flush=True)
            arms[key] = arm
            if smoke:
                return {"setup": setup, "counts": counts}
        fixed = dict(rewrite.counts)
        tail = []
        for group, order in enumerate(orders):
            if group:
                time.sleep(4)
            for key in sequence(group, order, reverse):
                arm = arms[key]
                start = time.perf_counter()
                gpu = arm.advance(COUNT)
                wall = (time.perf_counter() - start) * 1000 / COUNT
                native = check(key, arm, refs[key], held)
                print("window", group, key, arm.cursor, round(gpu, 4), flush=True)
                rows.append(
                    {
                        "key": key,
                        "step": arm.cursor,
                        "group": group,
                        "gpu_ms": gpu,
                        "wall_ms": wall,
                        "native": native,
                    }
                )
        assert all(arm.cursor == 1700 for arm in arms.values())
        arm = arms["delayed"]
        while arm.cursor < 3000:
            arm.advance(COUNT)
            tail.append(check("delayed", arm, refs["delayed"], held))
            print("verify", arm.cursor, tail[-1], flush=True)
        assert fixed == dict(rewrite.counts)
        for key, arm in arms.items():
            assert all(torch.isfinite(t).all() for t in arm.opt.state())
    return {
        **meta,
        "setup": setup,
        "counts": counts,
        "history": {key: arm.history for key, arm in arms.items()},
        "rows": rows,
        "orders": orders,
        "tail": tail,
        "sources": signatures(),
        "controls": {k: old.pair.signature(p) for k, p in files.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=711, choices=control.SEEDS)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        control.write(a.out, run(a.opt, a.seed, a.smoke))
