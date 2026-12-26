"""Pair complete 16-block Muon updates against the long-run control."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import train_nvfp4_tail as job

ROOT = job.OUT / "long"
CONFIG = SimpleNamespace(depth=16, steps=3000, interval=100)
PAIRS = ("mx_vod4", "bf16_vod4")


def read(root, name, seed):
    raw = (root / f"{name}-{seed}.json").read_bytes()
    r = json.loads(raw)
    if (
        r["source"] != job.source()
        or r["depth"] != CONFIG.depth
        or r["steps"] != CONFIG.steps
        or r["board"] != job.board()
    ):
        raise ValueError("Unmatched training reference")
    return r, sha256(raw).hexdigest()


def observe():
    def query(key, fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                f"--query-{key}={fields}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    processes = query("compute-apps", "pid")
    if any(int(pid) != os.getpid() for pid in processes.splitlines()):
        raise RuntimeError("GPU shared")
    fields = (
        "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used"
    )
    return dict(zip(fields.split(","), query("gpu", fields).split(", "), strict=True))


class Ready(Exception):
    pass


class Runner:
    def __init__(self, root, name, seed, ids):
        self.name = name
        self.ref, self.identity = read(root, name, seed)
        self.ids = ids
        if (
            job.digest([ids[: CONFIG.steps]]) != self.ref["tokens"]
            or job.digest([ids[CONFIG.steps :]]) != self.ref["heldout"]
        ):
            raise ValueError("Token mismatch")
        original = job.optimizer

        def make(model, masters):
            self.model = model
            self.masters = masters
            self.opt = original(model, masters)
            if job.digest(model.parameters()) != self.ref["init"]:
                raise ValueError("Changed starting parameters")
            return self.opt

        class Capture(job.replay.Replay):
            def __call__(runner, tokens):
                if (
                    runner.step.__name__ == "full"
                    and runner.count == 100
                    and not hasattr(self, "runner")
                ):
                    self.runner = runner
                    raise Ready
                return super().__call__(tokens)

        with (
            patch.object(job, "optimizer", make),
            patch.object(job.replay, "Replay", Capture),
        ):
            try:
                job.train(CONFIG, name, seed, ids)
            except Ready:
                pass
            else:
                raise ValueError("Missed the replay boundary")
        if self.runner.graph is None:
            raise ValueError("Uncaptured graph")
        self.tensors = list(
            job.replay.state_tensors(self.model, self.masters, self.opt)
        )
        self.position = 400
        self.rng = torch.cuda.get_rng_state()
        self.results = []
        self.verify()

    @torch.no_grad()
    def verify(self):
        if any(s["step"].item() != self.position for s in self.opt.adam.state.values()):
            raise ValueError("Optimizer step mismatch")
        ref = self.ref["records"][self.position // 100]
        if self.results:
            x = torch.stack(self.results)
            observed = {
                "train_loss": x[:, 0].mean().item(),
                "train_acc": x[:, 1].mean().item(),
                "grad_norm": x[:, 2].mean().item(),
                "max_norm": x[:, 2].max().item(),
                "clip_rate": (x[:, 2] > 1).float().mean().item(),
            }
            if len(x) != 100 or any(v != ref[k] for k, v in observed.items()):
                raise ValueError((self.name, "Update trajectory changed", observed))
        self.model.eval()
        for label in ("native", "common"):
            job.tail.common(self.model, label == "common")
            actual = torch.stack(
                [
                    torch.stack(job.metrics(self.model, t))
                    for t in self.ids[CONFIG.steps :]
                ]
            ).mean(0)
            if actual.tolist() != [ref[label]["loss"], ref[label]["accuracy"]]:
                raise ValueError((self.name, "Changed readout", label, actual))
        job.tail.common(self.model, False)
        self.model.train()
        print("VERIFIED", self.name, self.position, flush=True)

    def update(self):
        self.results.append(torch.stack(self.runner(self.ids[self.position])))
        self.position += 1


def profile(runners, paired, flip):
    current = None

    def prepare(label):
        nonlocal current
        if current is not None:
            current.rng = torch.cuda.get_rng_state()
        current = runners[label]
        torch.cuda.set_rng_state(current.rng)

    meta = {
        "A": runners["A"].name,
        "B": runners["B"].name,
        "command": sys.argv,
        "board": job.board(),
        "sources": job.source(),
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": {k: r.identity for k, r in runners.items()},
        "boundary": "complete training update, tokens already resident, CUDA graph, loss/accuracy/norm clones",
        "paired": sha256(Path(paired.__file__).read_bytes()).hexdigest(),
        "reverse": flip,
    }
    record = paired.measure(
        runners["A"].update,
        runners["B"].update,
        metadata=meta,
        gap=4.0,
        warmup=0,
        repeats=6,
        tolerance=0.02,
        prepare=prepare,
        observe=observe,
    )
    current.rng = torch.cuda.get_rng_state()
    for k, r in runners.items():
        if r.position != 496:
            raise ValueError("Unexpected sample count")
        torch.cuda.set_rng_state(r.rng)
        for _ in range(4):
            r.update()
        r.rng = torch.cuda.get_rng_state()
        r.verify()
        times = [v for g in record["groups"] for v in g[k]]
        q = quantiles(times, n=100, method="inclusive")
        record[r.name] = {
            "median": median(times),
            "p95": q[94],
            "p99": q[98],
            "n": len(times),
            "state500": job.digest(r.tensors),
        }
    if not runners["A"].rng.equal(runners["B"].rng):
        raise ValueError("Changed backward random stream")
    return record


def run(a):
    spec = importlib.util.spec_from_file_location("paired_bench", a.helper)
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    ids = job.eden_matrix.make_ids(
        SimpleNamespace(batch=8, seq=512, steps=CONFIG.steps), job.TOKENS, False
    )
    base = Runner(a.root, "pre", a.seed, ids)
    snapshot = [v.detach().clone() for v in base.tensors]
    state = base.rng.clone()
    flip = a.seed % 2 == 0
    reports = {}
    for mode in reversed(PAIRS) if flip else PAIRS:
        candidate = Runner(a.root, mode, a.seed, ids)
        if not state.equal(candidate.rng):
            raise ValueError("Wrong random stream at entry")
        with torch.no_grad():
            torch._foreach_copy_(base.tensors, snapshot)
        base.position = 400
        base.runner.count = 100
        base.rng = state.clone()
        base.results.clear()
        runners = {"A": candidate, "B": base} if flip else {"A": base, "B": candidate}
        rec = profile(runners, paired, flip)
        print(mode, rec["summary"], flush=True)
        reports[mode] = rec
        del runners, candidate
    if len({r["pre"]["state500"] for r in reports.values()}) != 1:
        raise ValueError("Restored NVFP4 control changed across pairs")
    with (a.root / f"timing-{a.seed}.json").open("x") as f:
        json.dump(reports, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(713, 714))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
