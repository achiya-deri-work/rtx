"""Repeat the D512 learning experiment with fused AdamW on all parameters."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch._inductor import config

from . import train_d512_learning as muon

perf, old, audit = muon.perf, muon.old, muon.audit


def run(case, dest):
    start = time.monotonic()
    if dest.exists():
        raise FileExistsError(dest)
    path, control = muon.control(case)
    cfg = argparse.Namespace(**control["setup"])
    cfg.compile = "fused"
    cfg.optimizer = "adamw"
    cfg.fast_heads = False
    cfg.layout = perf.layers.Layout(**cfg.layout)
    if control["board"] != perf.job.board() or cfg.tune or cfg.profile:
        raise ValueError("Unmatched board or search")
    corpus = np.load(perf.job.TOKENS, mmap_mode="r")
    stride = cfg.batch * 513
    if len(corpus) < old.MAX_STEPS * stride + old.HELD_SEQUENCES * 513:
        raise ValueError("Overlapping holdout")

    def data(chunk):
        return torch.as_tensor(chunk.astype(np.int64), device="cuda").view(
            -1, cfg.batch, 513
        )

    ids = data(corpus[: old.MAX_STEPS * stride])
    held = data(corpus[-old.HELD_SEQUENCES * 513 :])
    if perf.job.digest([ids[: perf.STEPS + 10]]) != control["tokens"]:
        raise ValueError("Changed stream")
    order = ("mx", "nv")[:: -1 if cfg.reverse else 1]
    # Make an independent 53-step control with the original embedding
    # backward and separate rotary and gradient preparation.
    prefix = {}
    with (
        audit.panels.bench.layer.dispatch(*cfg.token_panel),
        muon.frozen.deploy(control["frozen"]),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=old.full.BackwardDraws(cfg.layout, cfg.batch * 512),
        ),
    ):
        for mode in order:
            torch.compiler.reset()
            base = old.Training(mode, cfg, ids)
            base.until(perf.STEPS)
            prefix[mode] = base.finish(False)
            del base
            gc.collect()
            torch.cuda.empty_cache()

    with (
        audit.rotary.deploy(),
        audit.ordered.embedding.deploy(),
        audit.panels.bench.layer.dispatch(*cfg.token_panel),
        muon.frozen.deploy(control["frozen"]),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=old.full.BackwardDraws(cfg.layout, cfg.batch * 512),
        ),
    ):
        arms = {}
        for mode in order:
            torch.compiler.reset()
            arms[mode] = old.Training(mode, cfg, ids)
            gc.collect()
            torch.cuda.empty_cache()
        for step in old.MILESTONES:
            while arms["mx"].n < step:
                target = min(step, arms["mx"].n + 50)
                for mode in order:
                    arms[mode].until(target)
                order = order[::-1]
            if step == perf.STEPS:
                for mode, arm in arms.items():
                    arm.finish(False)
                    for key in ("init", "plans", "rng", "scores", "end"):
                        if arm.setup[key] != prefix[mode][key]:
                            raise ValueError(("Changed AdamW trajectory", mode, key))
                    if arm.setup["init"] != control["models"][mode]["init"]:
                        raise ValueError("Changed initialization")
                print("VERIFIED prefix", step, flush=True)
            for mode in order:
                arms[mode].evaluate(held, step, "matched")
        for r in arms["mx"].readouts[-len(old.LATE) :]:
            arms["nv"].budget(r["ms"])
            arms["nv"].evaluate(held, r["step"], "time")
        rows = {mode: arm.snapshot() for mode, arm in arms.items()}
    result = {
        "board": control["board"],
        "seed": cfg.seed,
        "batch": cfg.batch,
        "optimizer": cfg.optimizer,
        "torch": control["torch"],
        "schedule": muon.frozen.digest(path),
        "source": audit.source(old),
        "driver": muon.frozen.digest(Path(__file__)),
        "tokens": perf.job.digest([ids[: old.LATE[-1]]]),
        "extended": perf.job.digest([ids[: arms["nv"].n]]),
        "held": perf.job.digest([held]),
        "elapsed": time.monotonic() - start,
        "prefix": prefix,
        "models": rows,
    }
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=muon.CASES)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.case, a.dest)
