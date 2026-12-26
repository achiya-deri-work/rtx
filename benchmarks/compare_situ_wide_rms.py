"""Compare complete optimizer rules within matched four-way E128 replay blocks."""

import argparse
import gc
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_situ_wide_rms as study
from .compare_situ_muon_rms import observe

job = study.parent.job
task = study.parent
COUNT = 50
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")
KEYS = ("nv_shape", "mx_shape", "nv_rms", "mx_rms")
SEED = 721


def order(group):
    # Balance precision and optimizer independently. Each of the four arms
    # sees the same data before progressing to the next 50 updates.
    seq = ORDERS[group]
    for i in range(4):
        for p in seq[2 * i : 2 * i + 2]:
            keys = ("shape", "rms") if (i + group) % 2 == 0 else ("rms", "shape")
            for rule in keys:
                yield ("nv" if p == "A" else "mx") + "_" + rule


def run(snapshot):
    cfg = task.control.configuration(
        "muon", task.control.study.load(task.control.REFERENCE)
    )
    cfg.seed = SEED
    cfg.inline_phases = True
    source = task.arrays(SEED)
    ref = task.control.study.load(task.ROOT / f"muon{SEED}.json")
    hashes = {k: task.digest(v) for k, v in source.items()}
    assert hashes == ref["hashes"]
    ids = torch.as_tensor(source["train"].astype(np.int64), device="cuda")
    held = torch.as_tensor(source["primary"].astype(np.int64), device="cuda")
    meta = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "hashes": hashes,
        "seed": SEED,
        "sources": study.signatures(),
        "script": task.control.signature(Path(__file__)),
        "setup": {},
        "rows": [],
        "hardware": [],
        "init": ref["init"],
        "history": {},
        "eval": {},
    }
    with task.packed.test.setup("muon") as rewrite:
        arms = {}
        for k in KEYS:
            nv = k.startswith("nv")
            label = "packed" if nv else "baseline"
            allocated = torch.cuda.memory_allocated()
            with ExitStack() as stack:
                if k.endswith("rms"):
                    stack.enter_context(
                        patch.object(
                            study.situ_h128_muon, "solve", study.situ_wide_rms.solve
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            study.situ_bank_finish,
                            "muon_bank",
                            study.situ_wide_rms.packed,
                        )
                    )
                arm = (
                    task.packed.create(cfg, ids, "grouped")
                    if nv
                    else job.Arm(cfg, "mx", ids)
                )
            arms[k] = arm
            assert arm.opt.dense_plan is not None and arm.init == ref["init"]
            arm.advance(100 - arm.cursor)
            task.check(arm)
            meta["setup"][k] = torch.cuda.memory_allocated() - allocated
            if k.endswith("shape"):
                assert arm.history == ref["history"][label][:100]
            else:
                assert arm.history[0] == ref["history"][label][0]
            print("ready", k, arm.history[-1], flush=True)
        for group in range(4):
            if group:
                time.sleep(4)
            meta["hardware"].append(observe())
            for k in order(group):
                arm = arms[k]
                start = time.perf_counter()
                gpu_ms = arm.advance(COUNT)
                wall_ms = 1000 * (time.perf_counter() - start) / COUNT
                task.check(arm)
                meta["rows"].append(
                    {
                        "key": k,
                        "step": arm.cursor,
                        "group": group,
                        "wall_ms": wall_ms,
                        "gpu_ms": gpu_ms,
                        "phase_ms": arm.phase_times[-1],
                    }
                )
            print("group", group, arm.cursor, flush=True)
        for k, arm in arms.items():
            torch.cuda.set_rng_state(arm.rng)
            task.check(arm)
            meta["history"][k] = arm.history
            if k.startswith("nv"):
                assert not arm.opt.repaired
        meta["counts"] = dict(rewrite.counts)
        task.control.write(snapshot, meta)
        # No more updates. Release capture-only storage before evaluating
        # four resident models, including the last replay's gradient buffers.
        torch.cuda.synchronize()
        for arm in arms.values():
            arm.model.zero_grad(set_to_none=True)
            arm.replay.graph.reset()
            del arm.replay
        gc.collect()
        torch.cuda.empty_cache()
        for k, arm in arms.items():
            torch.cuda.set_rng_state(arm.rng)
            meta["eval"][k] = task.measure(arm.fn, held)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.path.exists():
        raise FileExistsError(args.path)
    task.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        task.control.write(args.path, run(args.path.with_suffix(".timed.json")))
