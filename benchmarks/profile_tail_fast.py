"""Measure complete dense training steps with matched search and graph replay."""

import argparse
import gc
import json
import time
from dataclasses import asdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median, quantiles

import numpy as np
import torch

from . import profile_tail_updates as devices
from . import tail_fast_layers as layers
from . import tail_fast_muon as fast
from .compare_situ_backward import ORDERS

batch = layers.batch
job = batch.job
STAGES = ("start", "forward", "backward", "cast", "clip", "optimizer", "refresh")
WARM = 5
REPS = 3
STEPS = WARM + 16 * REPS


def source():
    return sha256(
        Path(__file__).read_bytes()
        + Path(layers.__file__).read_bytes()
        + Path(fast.__file__).read_bytes()
        + Path(layers.__file__).with_name("tail_fast_rope.py").read_bytes()
        + batch.source().encode()
    ).hexdigest()


def optimizer(model, masters, layout, kind):
    if kind == "adamw":
        return torch.optim.AdamW(
            [
                {"params": [w for w in masters if w.ndim == 1], "weight_decay": 0.0},
                {"params": [w for w in masters if w.ndim != 1], "weight_decay": 0.1},
            ],
            lr=job.LR,
            betas=(0.9, 0.95),
            capturable=True,
            fused=True,
        )
    if layout == layers.Layout():
        return batch.train.h.heads(model, masters)
    opt = job.optimizer(model, masters)
    for i, (master, views) in enumerate(opt.slices):
        if len(views) == 3:
            heads = layout.width // layout.head
            if master.shape != (3 * layout.width, layout.width):
                raise ValueError("Expected QKV")
            opt.slices[i] = (
                master,
                [v.requires_grad_() for v in master.detach().chunk(3 * heads)],
            )
    opt.muon.param_groups[0]["params"] = [v for _, vs in opt.slices for v in vs]
    return opt


def stats(v):
    q = quantiles(v, n=100, method="inclusive")
    return {"n": len(v), "ms": median(v), "p95": q[94], "p99": q[98]}


def summarize(groups, tokens):
    if tuple(g["order"] for g in groups) != ORDERS or any(
        len(g[k]) != 4 for k in ("mx", "nv") for g in groups
    ):
        raise ValueError("Incomplete paired measurement")
    ratios = [median(g["mx"]) / median(g["nv"]) for g in groups]
    rows = {mode: stats([v for g in groups for v in g[mode]]) for mode in ("mx", "nv")}
    for row in rows.values():
        row["tps"] = tokens * 1000 / row["ms"]
    return {
        "ratios": ratios,
        "speed": median(ratios),
        "all_pass": min(ratios) >= 1.3,
        **rows,
    }


class Runner:
    def __init__(self, mode, args, ids):
        self.mode = mode
        self.ids = ids
        self.n = 0
        self.rows = []
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        self.model = layers.backbone(args.layout, args.seed)
        init = job.digest(self.model.parameters())
        self.setup = {
            "init": init,
            "params": sum(w.numel() for w in self.model.parameters()),
        }
        if args.layout == layers.Layout():
            ref = batch.read("pre" if mode == "nv" else "mx", args.seed)
            if init != ref["init"]:
                raise ValueError("Different starting parameters")
        rng = torch.cuda.get_rng_state()
        self.setup["plans"] = layers.apply(
            self.model, mode, args.batch * 512, args.tune
        )
        if (
            not rng.equal(torch.cuda.get_rng_state())
            or job.digest(self.model.parameters()) != init
        ):
            raise ValueError("Tuning changed weights or RNG")
        self.setup["prepare_s"] = time.monotonic() - start
        self.params = list(self.model.parameters())
        self.masters = [
            v.detach().float().clone().requires_grad_() for v in self.params
        ]
        self.opt = optimizer(self.model, self.masters, args.layout, args.optimizer)
        self.fast_heads = (
            getattr(args, "fast_heads", False) and args.optimizer == "muon"
        )
        self.adam = self.opt if args.optimizer == "adamw" else self.opt.adam
        self.buf = ids[0].clone()
        self.metrics = job.metrics
        if args.compile != "eager":
            self.compiler_check(args)
        self.setup["audit_peak_mib"] = (
            torch.cuda.max_memory_allocated() - baseline
        ) / 2**20
        torch.cuda.reset_peak_memory_stats()
        for _ in range(WARM):
            self.buf.copy_(ids[self.n])
            self.rows.append(torch.stack(self.update()))
            self.n += 1
        self.graph, self.val = self.capture()
        self.rng = torch.cuda.get_rng_state()
        torch.cuda.synchronize()
        self.setup["peak_mib"] = (torch.cuda.max_memory_allocated() - baseline) / 2**20
        self.setup["setup_s"] = time.monotonic() - start
        print("READY", mode, self.setup["peak_mib"], self.setup["setup_s"], flush=True)

    def compiler_check(self, args):
        def gradients():
            self.model.zero_grad(set_to_none=True)
            loss, acc = self.metrics(self.model, self.buf)
            loss.backward()
            return loss.detach(), acc, torch.cat([v.grad.view(-1) for v in self.params])

        rng = torch.cuda.get_rng_state()
        ref, acc, base = gradients()
        final = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        opts = {"triton.cudagraphs": False, "fallback_random": True}
        layers.compile_common(self.model, opts, fused=args.compile == "fused")
        loss, accuracy, grad = gradients()
        cos = torch.nn.functional.cosine_similarity(
            base.float(), grad.float(), dim=0
        ).item()
        relative = ((base.float() - grad.float()).norm() / base.float().norm()).item()
        self.setup["compiler"] = {
            "eager_loss": ref.item(),
            "loss": loss.item(),
            "eager_acc": acc.item(),
            "accuracy": accuracy.item(),
            "grad_cosine": cos,
            "grad_relative_l2": relative,
            "same_rng": final.equal(torch.cuda.get_rng_state()),
        }
        print("COMPILED", self.mode, self.setup["compiler"], flush=True)
        if not (
            cos > 0.995
            and relative < 0.10
            and abs((loss - ref).item()) < 0.01
            and self.setup["compiler"]["same_rng"]
        ):
            raise ValueError("Unexpected compilation change")
        torch.cuda.set_rng_state(rng)

    def update(self, mark=lambda name: None):
        mark("start")
        self.model.zero_grad(set_to_none=True)
        loss, acc = self.metrics(self.model, self.buf)
        mark("forward")
        loss.backward()
        mark("backward")
        for p, w in zip(self.params, self.masters, strict=True):
            w.grad = p.grad.float()
        mark("cast")
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, foreach=True)
        mark("clip")
        if self.fast_heads:
            fast.step(self.opt, fast_norm=True)
        else:
            self.opt.step()
        mark("optimizer")
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.masters)
        mark("refresh")
        return loss.detach(), acc, norm

    def capture(self, **kwargs):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = self.update(**kwargs)
        return graph, out

    def advance(self):
        self.buf.copy_(self.ids[self.n])
        self.graph.replay()
        self.rows.append(torch.stack(self.val))
        self.n += 1

    def tensors(self):
        if self.opt is not self.adam:
            return list(job.replay.state_tensors(self.model, self.masters, self.opt))
        return [
            *self.params,
            *self.masters,
            *[
                v[k]
                for v in self.adam.state.values()
                for k in ("step", "exp_avg", "exp_avg_sq")
            ],
        ]

    def phases(self, *, release=False):
        # Verify that adding instrumentation reproduces both uninstrumented
        # updates and the CUDA draws across distinct inputs.
        state = self.tensors()
        before = [t.detach().clone() for t in state]
        torch.cuda.set_rng_state(self.rng)
        expected = []
        for t in self.ids[STEPS:]:
            self.buf.copy_(t)
            self.graph.replay()
            expected.append(torch.stack(self.val))
        ref = job.digest(state)
        rng = torch.cuda.get_rng_state()
        if release:
            # The measured graph is finished. Reclaim its private activation
            # pool before capturing the instrumented graph at 32K tokens.
            del self.graph, self.val
            gc.collect()
            torch.cuda.empty_cache()
        with torch.no_grad():
            torch._foreach_copy_(state, before)
        del before
        torch.cuda.set_rng_state(self.rng)
        marks = {k: torch.cuda.Event(enable_timing=True, external=True) for k in STAGES}
        graph, v = self.capture(mark=lambda key: marks[key].record())
        samples = []
        for i, t in enumerate(self.ids[STEPS:]):
            self.buf.copy_(t)
            graph.replay()
            marks["refresh"].synchronize()
            if not torch.stack(v).equal(expected[i]):
                raise ValueError("Instrumentation changed metrics")
            if i >= 2:
                samples.append(
                    {b: marks[a].elapsed_time(marks[b]) for a, b in pairwise(STAGES)}
                )
        if ref != job.digest(state) or not torch.cuda.get_rng_state().equal(rng):
            raise ValueError("Instrumentation changed optimizer or RNG")
        return {
            "samples": samples,
            "median": {k: median(r[k] for r in samples) for k in STAGES[1:]},
            "verified": ref,
        }

    def finish(self, profile):
        scores = torch.stack(self.rows)
        if (
            self.n != STEPS
            or any(v["step"].item() != STEPS for v in self.adam.state.values())
            or not scores.isfinite().all()
            or not (scores[:, 2] > 0).all()
        ):
            raise ValueError("Invalid update sequence")
        self.setup.update(
            scores=scores.tolist(),
            end=job.digest(self.tensors()),
            rng=job.digest([self.rng]),
        )
        if profile:
            self.setup["phases"] = self.phases(release=True)
            print("PHASES", self.mode, self.setup["phases"]["median"], flush=True)
        return self.setup


def run(args):
    if args.dest.exists():
        raise FileExistsError(args.dest)
    total = (STEPS + 10) * args.batch * 513
    data = np.load(job.TOKENS, mmap_mode="r")
    ids = torch.as_tensor(data[:total].astype(np.int64), device="cuda").reshape(
        -1, args.batch, 513
    )
    runners = {}
    order = ("mx", "nv")[:: -1 if args.reverse else 1]
    pre = devices.observe()
    for mode in order:
        torch.compiler.reset()
        runners[mode] = Runner(mode, args, ids)
        gc.collect()
        torch.cuda.empty_cache()
    if len({r.setup["init"] for r in runners.values()}) != 1:
        raise ValueError("Different initializations")
    groups = []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i, seq in enumerate(ORDERS):
        if i:
            time.sleep(4)
        row = {"order": seq, "mx": [], "nv": [], "before": devices.observe()}
        for label in seq:
            key = order[label == "B"]
            r = runners[key]
            torch.cuda.set_rng_state(r.rng)
            start.record()
            for _ in range(REPS):
                r.advance()
            end.record()
            end.synchronize()
            r.rng = torch.cuda.get_rng_state()
            row[key].append(start.elapsed_time(end) / REPS)
        row["after"] = devices.observe()
        groups.append(row)
    summary = summarize(groups, args.batch * 512)
    print("SUMMARY", summary, flush=True)
    results = {k: r.finish(args.profile) for k, r in runners.items()}
    out = {
        "setup": vars(args) | {"dest": str(args.dest), "layout": asdict(args.layout)},
        "source": source(),
        "before": pre,
        "board": job.board(),
        "torch": str(torch.__version__),
        "tokens": job.digest([ids]),
        "groups": groups,
        "summary": summary,
        "models": results,
        "reps": REPS,
        "steps": STEPS,
    }
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    with args.dest.open("x") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--shape", nargs=4, type=int, default=(512, 1280, 16, 64))
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument(
        "--compile",
        choices=("eager", "common", "fused"),
        default="common",
    )
    p.add_argument("--seed", type=int, choices=(713, 714), default=713)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--fast-heads", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.batch < 1 or (args.fast_heads and args.optimizer != "muon"):
        p.error("Expected positive batch size and Muon with --fast-heads")
    args.layout = layers.Layout(*args.shape)
    batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        run(args)
