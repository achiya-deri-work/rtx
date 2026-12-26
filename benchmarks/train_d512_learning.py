"""Equal targets and equal measured time on the tuned D512 update graphs."""

import argparse
import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._inductor import config

from . import report_d512_update as audit
from . import train_tail_thorough as old

frozen, perf = old.frozen, old.perf
CASES = ("d512-m16-1", "d512-m32-0")
ROOT = audit.root


def control(name):
    if name not in CASES:
        raise ValueError("Expected a fused D512 study")
    list(audit.audit(name))
    path = ROOT / "rotary" / "lt" / (name + ".json")
    return path, json.loads(path.read_text())


def run(name, dest):
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    path, prior = control(name)
    cfg = argparse.Namespace(**prior["setup"])
    # WholeModel selects its full decoder through the original fused compile flag.
    cfg.compile = json.loads((old.ROOT.parent / path.name).read_text())["setup"][
        "compile"
    ]
    cfg.layout = perf.layers.Layout(**cfg.layout)
    if (
        cfg.layout != perf.layers.Layout()
        or prior["board"] != perf.job.board()
        or cfg.optimizer != "muon"
        or cfg.batch not in (32, 64)
        or cfg.tune
        or cfg.profile
    ):
        raise ValueError("Unmatched D512 setup")
    corpus = np.load(perf.job.TOKENS, mmap_mode="r")
    if len(corpus) < (old.MAX_STEPS * cfg.batch + old.HELD_SEQUENCES) * 513:
        raise ValueError("Training would overlap validation")

    def sequence(part):
        return torch.as_tensor(part.astype(np.int64), device="cuda").reshape(
            -1, cfg.batch, 513
        )

    ids = sequence(corpus[: old.MAX_STEPS * cfg.batch * 513])
    held = sequence(corpus[-old.HELD_SEQUENCES * 513 :])
    if perf.job.digest([ids[: perf.STEPS + 10]]) != prior["tokens"]:
        raise ValueError("Unmatched data")
    perf.devices.observe()
    solver = frozen.lt.DenseSolver()
    group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
    for shape in frozen.lt.geometry(cfg.layout):
        solver.prepare(shape, group)
    order = ("mx", "nv")[:: -1 if cfg.reverse else 1]
    with (
        audit.rotary.deploy(),
        audit.ordered.embedding.deploy(),
        audit.panels.bench.layer.dispatch(*cfg.token_panel),
        frozen.deploy(prior["frozen"]),
        patch.object(perf.fast, "orthogonalize", solver),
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
                        if (
                            json.loads(json.dumps(arm.setup[key], allow_nan=False))
                            != prior["models"][mode][key]
                        ):
                            raise ValueError(("Changed D512 prefix", mode, key))
                print("VERIFIED prefix", step, flush=True)
            for mode in order:
                arms[mode].evaluate(held, step, "matched")
        for r in arms["mx"].readouts[-len(old.LATE) :]:
            arms["nv"].budget(r["ms"])
            arms["nv"].evaluate(held, r["step"], "time")
        rows = {mode: arm.snapshot() for mode, arm in arms.items()}
    result = {
        "board": prior["board"],
        "seed": cfg.seed,
        "batch": cfg.batch,
        "optimizer": cfg.optimizer,
        "torch": prior["torch"],
        "prefix": frozen.digest(path),
        "source": audit.source(old),
        "driver": frozen.digest(Path(__file__)),
        "tokens": perf.job.digest([ids[: old.LATE[-1]]]),
        "extended": perf.job.digest([ids[: arms["nv"].n]]),
        "held": perf.job.digest([held]),
        "elapsed": time.monotonic() - start,
        "solver": list(solver.meta.values()),
        "models": rows,
    }
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.case, a.dest)
