"""Independent E128 packed and full MXFP8 training with fixed evaluation policies."""

import argparse
import gc
import hashlib
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import compare_situ_bank_finish as packed
from .train_situ_h128_learning import TOKENS

control = packed.control
job = packed.job
ROOT = packed.ROOT.parent / "holdout"
SEEDS = (721, 722, 723)
BATCH = 64
LENGTH = 512
END = 3000
LATE = tuple(range(2600, 3100, 100))
SPLITS = ("primary", "adjacent")
VIEWS = ("native", "last", "common")


def sources():
    return {
        **packed.sources(),
        **{
            str(p.resolve().relative_to(Path.cwd())): control.signature(p)
            for p in (
                Path(__file__),
                Path("benchmarks/eden_matrix.py"),
                Path("benchmarks/train_situ_neighbors.py"),
                ROOT / "protocol.md",
                control.REFERENCE,
                *[control.ROOT / opt / "margins.json" for opt in ("adamw", "muon")],
            )
        },
    }


def permutation(seed):
    if seed not in SEEDS:
        raise ValueError("Expected an independent seed")
    return np.random.Generator(np.random.PCG64(seed)).permutation(END * BATCH)


def arrays(seed, corpus=TOKENS):
    data = np.load(corpus, mmap_mode="r")
    size = BATCH * (LENGTH + 1)
    if data.ndim != 1 or len(data) < (END + 32) * size:
        raise ValueError("Overlapping training and validation bytes")
    idx = permutation(seed)
    windows = data[: END * size].reshape(-1, LENGTH + 1)
    return {
        "train": windows[idx].reshape(END, BATCH, LENGTH + 1),
        "primary": data[-16 * size :].reshape(16, BATCH, LENGTH + 1),
        "adjacent": data[-32 * size : -16 * size].reshape(16, BATCH, LENGTH + 1),
    }


def digest(array):
    h = hashlib.sha256()
    for i in range(0, len(array), 64):
        h.update(np.ascontiguousarray(array[i : i + 64], dtype=np.int64))
    return h.hexdigest()


def measure(fn, held):
    score = packed.test.old.pair.evaluate(fn, held, True)[1]["score"]
    assert 0 < score[0] < float("inf") and 0 <= score[1] <= 1
    return score


def views(arm, model, fn, held):
    packed.previous.copy_model(arm, model)
    result = {}
    for key, indices in (("last", range(3)), ("common", ())):
        with ExitStack() as stack:
            for i in indices:
                for attr in ("self_attn", "mlp"):
                    stack.enter_context(
                        patch.object(
                            model.layers[i], attr, getattr(arm.model.layers[i], attr)
                        )
                    )
            result[key] = measure(fn, held)
    return result


def check(arm):
    assert arm.cursor == arm.opt.step.item() == len(arm.history) == arm.replay.count
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    assert torch.isfinite(torch.tensor(arm.history[-100:])).all()
    if isinstance(arm.opt, packed.grouped.Update):
        assert not arm.opt.repaired and not arm.opt.flags.any()
        for _, w in arm.opt.writers:
            assert (
                w.next.item()
                == w.master.bfloat16().abs().amax().float().clamp_min(1e-20).item()
            )
            assert w.next.item() <= w.outer.item() * 1792.0


def run(opt, seed):
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    assert (a.seq, a.batch, a.depth, a.experts) == (LENGTH, BATCH, 4, 128)
    src = arrays(seed)
    hashes = {k: digest(x) for k, x in src.items()}
    streams = {
        k: torch.as_tensor(v.astype(np.int64), device="cuda") for k, v in src.items()
    }
    ids = streams.pop("train")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    ref = control.study.load(packed.packed.paths(opt, 711)["delayed"])
    assert hashes["primary"] == ref["validation"] and uuid == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    meta = {
        "seed": seed,
        "opt": opt,
        "hashes": hashes,
        "device": uuid,
        "torch": str(torch.__version__),
        "sources": sources(),
    }
    arms = {}
    records = []
    setup = {}
    with packed.test.setup(opt) as rewrite:
        for k in ("packed", "baseline"):
            start = time.monotonic()
            live = torch.cuda.memory_allocated()
            arms[k] = (
                packed.create(a, ids, "grouped")
                if k == "packed"
                else job.Arm(a, "mx", ids)
            )
            arm = arms[k]
            assert arm.cursor == 12 and arm.ids is ids
            assert (arm.opt.dense_plan is not None) == (opt == "muon")
            check(arm)
            setup[k] = {
                "seconds": time.monotonic() - start,
                "allocated": torch.cuda.memory_allocated() - live,
            }
        nv, mx = arms.values()
        assert nv.init == mx.init and nv.init != ref["init"]
        assert isinstance(nv.opt, packed.grouped.Update) and len(nv.opt.writers) == 8
        print("paired", opt, seed, nv.init, flush=True)
        for step in range(100, END + 1, 100):
            record = {"step": step}
            order = ("packed", "baseline")
            if (seed + step // 100) % 2:
                order = order[::-1]
            for k in order:
                arm = arms[k]
                n = step - arm.cursor
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                gpu = arm.advance(n)
                wall = (time.perf_counter() - start) * 1000 / n
                peak = torch.cuda.max_memory_allocated() - before
                check(arm)
                scores = {}
                if k == "packed" and step == LATE[0]:
                    with torch.random.fork_rng(devices=[0]):
                        target = job.build(a, "mx")
                        fn = job.objective(target)
                for split in SPLITS if step in LATE else SPLITS[:1]:
                    held = streams[split]
                    score = measure(arm.fn, held)
                    scores[split] = {"native": score}
                    if k == "packed" and step in LATE:
                        scores[split].update(views(arm, target, fn, held))
                        assert measure(arm.fn, held) == score
                    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
                record[k] = {
                    "scores": scores,
                    "gpu_ms": gpu,
                    "wall_ms": wall,
                    "peak_extra": peak,
                    "steps": n,
                }
            records.append(record)
            if step == 100 or step % 500 == 0 or step in LATE:
                print(
                    "step",
                    opt,
                    seed,
                    step,
                    record["baseline"]["scores"]["primary"]["native"],
                    record["packed"]["scores"]["primary"],
                    flush=True,
                )
        assert all(
            torch.isfinite(t).all() for t in packed.test.state.named(nv).values()
        )
        assert all(torch.isfinite(t).all() for t in mx.opt.state())
        counts = dict(rewrite.counts)
    return {
        **meta,
        "setup": setup,
        "init": nv.init,
        "counts": counts,
        "records": records,
        "repairs": nv.opt.repaired,
        "history": {k: v.history for k, v in arms.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    control.settings()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            print("start", args.opt, seed, flush=True)
            result = run(args.opt, seed)
            control.write(path, result)
            print("saved", path, flush=True)
            gc.collect()
