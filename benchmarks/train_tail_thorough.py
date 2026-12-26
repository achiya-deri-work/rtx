"""D1024 paired learning with equal-update and measured CUDA-time readouts."""

import argparse
import gc
import json
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._inductor import config

from . import profile_tail_thorough as frozen
from .report_tail_thorough import timings

perf = frozen.perf
full = frozen.study.full
ROOT = full.report.ROOT / "thorough"
LATE = (1000, 1050, 1100, 1150, 1200)
MILESTONES = (53, 200, 400, 517, 700, 900, *LATE)
MAX_STEPS = 2100
HELD_SEQUENCES = 1024


class Training(full.WholeModel):
    def __init__(self, mode, args, ids):
        apply = perf.layers.apply
        self.views = {}

        def prepare(model, mode, tokens, tune):
            # Make read-only views before the training path replaces the linears.
            shared = {id(p): p for p in model.parameters()}
            bf = deepcopy(model, shared.copy())
            for layer in bf.layers:
                layer.mlp.mode = "bf16"
            self.views["bf16"] = bf.eval()
            if mode == "nv":
                mx = deepcopy(model, shared.copy())
                apply(mx, "mx", tokens, False)
                mx.layers = torch.nn.ModuleList(
                    perf.layers.CommonBlock(layer, perf.layers.normalized, full.core)
                    for layer in mx.layers
                )
                self.views["mx"] = mx.eval()
            return apply(model, mode, tokens, tune)

        with patch.object(perf.layers, "apply", prepare):
            super().__init__(mode, args, ids)
        self.views["native"] = self.model
        for view in self.views.values():
            if not all(
                a is b for a, b in zip(self.params, view.parameters(), strict=True)
            ):
                raise ValueError("Validation does not share live parameters")
        self.elapsed = 0.0
        self.intervals = []
        self.readouts = []

    def until(self, n):
        if not self.n < n <= len(self.ids):
            raise ValueError(("Invalid step", self.n, n))
        torch.cuda.set_rng_state(self.rng)
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        while self.n < n:
            self.advance()
        end.record()
        end.synchronize()
        self.rng = torch.cuda.get_rng_state()
        ms = start.elapsed_time(end)
        self.elapsed += ms
        self.intervals.append([n, ms])

    def budget(self, target):
        if target <= self.elapsed:
            raise ValueError("Overlapping time checkpoints")
        while True:
            mean = self.elapsed / (self.n - perf.WARM)
            remaining = (target - self.elapsed) / mean
            if remaining < 0.95:
                break
            self.until(self.n + max(1, min(50, int(0.94 * remaining))))
        if abs(self.elapsed - target) > target * 0.002:
            raise ValueError("Missed time window")

    @torch.no_grad()
    def evaluate(self, held, reference_step, kind):
        rng = torch.cuda.get_rng_state()
        self.model.eval()
        readout = {}
        for label, model in self.views.items():
            scores = torch.stack(
                [torch.stack(perf.job.metrics(model, b)) for b in held]
            )
            if not scores.isfinite().all():
                raise ValueError("Nonfinite validation")
            readout[label] = scores.tolist()
        self.model.train()
        if not rng.equal(torch.cuda.get_rng_state()):
            raise ValueError("Validation consumed randomness")
        if self.mode == "mx":
            readout["mx"] = readout["native"]
        print(
            "EVAL",
            self.mode,
            self.n,
            kind,
            reference_step,
            round(self.elapsed * 0.001, 2),
            {k: np.mean(t, axis=0).round(6).tolist() for k, t in readout.items()},
            flush=True,
        )
        self.readouts.append(
            {
                "step": self.n,
                "reference_step": reference_step,
                "kind": kind,
                "ms": self.elapsed,
                "held": readout,
                "device": perf.devices.observe(),
            }
        )

    def snapshot(self):
        if any(v["step"].item() != self.n for v in self.adam.state.values()):
            raise ValueError("Incomplete optimizer update")
        stats = torch.stack(self.rows)
        if (
            len(stats) != self.n
            or not stats.isfinite().all()
            or not (stats[:, 2] > 0).all()
        ):
            raise ValueError("Invalid training state")
        return {
            "setup": self.setup,
            "scores": stats.tolist(),
            "step": self.n,
            "intervals": self.intervals,
            "records": self.readouts,
            "final": perf.job.digest(self.tensors()),
            "rng": perf.job.digest([self.rng]),
        }


def run(reference, dest):
    started = time.monotonic()
    if dest.exists():
        raise FileExistsError(dest)
    ref, plans, hashes = frozen.load(reference, ROOT / "trials" / reference.stem)
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    if cfg.layout != perf.layers.Layout(1024, 2560, 8) or (
        cfg.optimizer,
        cfg.batch,
    ) not in (("adamw", 32), ("muon", 64)):
        raise ValueError("Expected a D1024 training pair")
    if ref["board"] != perf.job.board():
        raise ValueError("Different board")
    prior = ROOT / ("lt" if cfg.optimizer == "muon" else "model") / reference.name
    timings(reference.stem, prior, ref, plans, hashes)
    control = json.loads(prior.read_text())
    cfg.profile = cfg.tune = False
    corpus = np.load(perf.job.TOKENS, mmap_mode="r")
    if len(corpus) < (MAX_STEPS * cfg.batch + HELD_SEQUENCES) * 513:
        raise ValueError("Training would overlap validation")

    def sequence(part):
        return torch.as_tensor(part.astype(np.int64), device="cuda").reshape(
            -1, cfg.batch, 513
        )

    ids = sequence(corpus[: MAX_STEPS * cfg.batch * 513])
    held = sequence(corpus[-HELD_SEQUENCES * 513 :])
    if perf.job.digest([ids[: perf.STEPS + 10]]) != control["tokens"]:
        raise ValueError("Unmatched data")
    perf.devices.observe()
    solver = None
    if cfg.optimizer == "muon":
        solver = frozen.lt.DenseSolver()
        group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
        for shape in frozen.lt.geometry(cfg.layout):
            solver.prepare(shape, group)
    order = ("mx", "nv")[:: -1 if cfg.reverse else 1]
    with (
        frozen.deploy(plans),
        patch.object(perf.fast, "orthogonalize", solver) if solver else nullcontext(),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=full.BackwardDraws(cfg.layout, cfg.batch * 512),
        ),
    ):
        arms = {}
        for mode in order:
            torch.compiler.reset()
            arms[mode] = Training(mode, cfg, ids)
            gc.collect()
            torch.cuda.empty_cache()
        for step in MILESTONES:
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
                            != control["models"][mode][key]
                        ):
                            raise ValueError(("Failed short replay", mode, key))
                print("VERIFIED prefix", step, flush=True)
            for mode in order:
                arms[mode].evaluate(held, step, "matched")
        for checkpoint in arms["mx"].readouts[-len(LATE) :]:
            arms["nv"].budget(checkpoint["ms"])
            arms["nv"].evaluate(held, checkpoint["step"], "time")
        rows = {mode: arm.snapshot() for mode, arm in arms.items()}
    result = {
        "board": ref["board"],
        "seed": cfg.seed,
        "batch": cfg.batch,
        "optimizer": cfg.optimizer,
        "torch": ref["torch"],
        "prefix": frozen.digest(prior),
        "source": frozen.digest(Path(__file__)),
        "tokens": perf.job.digest([ids[: LATE[-1]]]),
        "extended": perf.job.digest([ids[: arms["nv"].n]]),
        "held": perf.job.digest([held]),
        "elapsed": time.monotonic() - started,
        "solver": list(solver.meta.values()) if solver else [],
        "models": rows,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.reference, a.dest)
