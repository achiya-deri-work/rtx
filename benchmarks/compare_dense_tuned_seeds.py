"""Recheck cached dense schedules and extend NVFP4 to the MXFP8 clock.

Use an existing check_dense_eden_stack work directory for one width and
optimizer. Seed 741 resumes its verified step-1500 state. The other seeds
train from scratch, interleaving the full MXFP8 and NVFP4 updates.
"""

import gc
import json
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import check_dense_eden_stack as stack
from .report_dense_eden_stack import collect, reference_dir, review
from .restart_dense_eden_stack import restore

train = stack.train
END = 1500
LIMIT = 2400


def read(path):
    return json.loads(path.read_bytes())


def extend(nv, pair, seed):
    assert len(nv.history) == nv.cursor == END
    a = SimpleNamespace(seed=seed, steps=LIMIT, batch=16, seq=512)
    ids, task = train.batches(train.DATA, a)
    held = ids[LIMIT:]
    nv.ids = ids[:LIMIT]
    assert stack.job.digest(nv.ids[:END].split(64)) == pair["data"]
    assert stack.job.digest([held]) == pair["validation"]
    assert nv.history == pair["history"]["B"]
    score = nv.check(held)
    assert score == next(r["native"] for r in reversed(pair["rows"]) if r["arm"] == "B")
    assert torch.equal(nv.rng, torch.cuda.get_rng_state())
    # Keep the archived paired horizon independent from the continuation.
    nv.history = nv.history.copy()
    costs = {
        k: sum(r["wall_ms"] for r in pair["rows"] if r["arm"] == k) * 93 for k in "AB"
    }
    spent = costs["B"]
    tail = []
    while nv.cursor < LIMIT:
        avg = spent / (nv.cursor - 12)
        count = min(93, LIMIT - nv.cursor, int((costs["A"] - spent) / avg * 0.98) - 1)
        if count <= 0:
            break
        start = time.perf_counter()
        gpu = nv.advance(count)
        ms = (time.perf_counter() - start) * 1000
        spent += ms
        stack.verify(nv, pair["opt"])
        tail.append(
            {"count": count, "wall_ms": ms, "gpu_ms_per_step": gpu, "step": nv.cursor}
        )
    assert nv.cursor > END and all(torch.isfinite(t).all() for t in nv.opt.state())
    assert torch.isfinite(torch.tensor(nv.history)).all()
    final = nv.check(held)
    assert torch.equal(nv.rng, torch.cuda.get_rng_state())
    print(
        "clock",
        pair["opt"],
        seed,
        nv.cursor,
        spent / costs["A"],
        score,
        final,
        flush=True,
    )
    return {
        "capacity": LIMIT,
        "consumed": stack.job.digest(nv.ids[: nv.cursor].split(64)),
        "train_bytes": task["train_bytes"],
        "elapsed_ms": spent,
        "fraction": spent / costs["A"],
        "paired_ms": costs,
        "rows": tail,
        "history": nv.history[END:],
        "start": score,
        "end": final,
        "step": nv.cursor,
        "final_state": stack.mark(nv),
    }


def run_seed(opt, root, width, seed, anchor):
    plans = root / "plans.json"
    pre = anchor["train"]
    ref_path = reference_dir(width, opt) / f"{opt}{seed}.json"
    ref = read(ref_path)
    assert (
        pre["device"] == ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    )
    assert pre["torch"] == ref["torch"] == str(torch.__version__)
    assert pre["screen"] == ref["screen"] == sha256(plans.read_bytes()).hexdigest()
    tuning = []

    def factory(args, key):
        model = stack.build(args, key)
        if key == "publish":
            tuning.extend(stack.tune(model, root / "training"))
            for t, old in zip(tuning, anchor["restart"]["tuning"], strict=True):
                assert (
                    t["trials"] == 0
                    and t["key"] == old["key"]
                    and t["plan"] == old["plan"]
                )
                if "phases" in old:
                    assert t["phases"] == old["phases"]
        return model

    live = []

    def check(arm, mode):
        stack.verify(arm, mode)
        if arm.key == "publish" and arm.cursor == END:
            live.append(arm)

    with (
        stack.harness(width) as rule,
        patch.object(train, "build", factory),
        patch.object(train, "verify", check),
    ):
        if seed == 741:
            pair = read(root / "train.json")
            assert pair == pre
            a = SimpleNamespace(
                opt=opt,
                seed=seed,
                batch=16,
                seq=512,
                steps=END,
                inline_phases=True,
                masked_bytes=True,
                group_dense_muon=opt == "muon",
                plans=read(plans),
            )
            ids, task = train.batches(train.DATA, a)
            assert task == pair["task"]
            nv = train.DecoderArm(a, "publish", ids, model_factory=factory)
            assert nv.init == pre["init"]
            restore(nv, root / "state.pt")
            stack.verify(nv, opt)
            assert stack.mark(nv) == pre["marks"][0]
        else:
            pair = train.run(opt, seed, plans, 93, None, group_dense_muon=opt == "muon")
            (nv,) = live
        for key in (
            "opt",
            "seed",
            "device",
            "torch",
            "recipe",
            "params",
            "data",
            "validation",
            "task",
            "orders",
            "init",
            "start_scores",
            "screen",
            "history",
        ):
            assert pair[key] == ref[key], key
        for row, old in zip(pair["rows"], ref["rows"], strict=True):
            for key in ("group", "arm", "step", "native", "common"):
                assert row.get(key) == old.get(key), key
        assert dict(rule.counts) == pre["counts"]
        result = {
            "seed": seed,
            "width": width,
            "opt": opt,
            "reference": sha256(ref_path.read_bytes()).hexdigest(),
            "tuning": tuning,
            "counts": dict(rule.counts),
            "start_state": stack.mark(nv),
        }
        if seed != 741:
            result["pair"] = pair
        result["continuation"] = extend(nv, pair, seed)
        assert dict(rule.counts) == pre["counts"]
        result["source"] = {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    "benchmarks/compare_dense_tuned_seeds.py",
                    "benchmarks/check_dense_eden_stack.py",
                    "benchmarks/train_masked_dense.py",
                    "benchmarks/restart_dense_eden_stack.py",
                    "benchmarks/e32_masked.py",
                    "rtx/experimental_eden_layers.py",
                    "rtx/experimental_dense_inductor.py",
                ),
            )
        }
        return result


def run(opt, root, width):
    anchor = {
        "train": read(root / "train.json"),
        "restart": read(root / "restart.json"),
        "trials": collect(root),
    }
    review(
        **anchor,
        reference=(reference_dir(width, opt) / f"{opt}741.json").read_bytes(),
    )
    assert anchor["train"]["recipe"]["width"] == width
    for seed in train.SEEDS:
        path = root / f"matched{seed}.json"
        if path.exists():
            old = read(path)
            assert (old["opt"], old["width"], old["seed"]) == (opt, width, seed)
            print("existing", path, flush=True)
            continue
        torch.compiler.reset()
        gc.collect()
        result = run_seed(opt, root, width, seed, anchor)
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    stack.main(run)
