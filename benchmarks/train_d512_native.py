"""Compare native draws to the original NVFP4 update, then to genuine MXFP8."""

import argparse
import gc
import json
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._inductor import config

from . import compare_d512_native as layers
from . import train_d512_rotary as rotary
from .d512_native_rng import NativeDraws

perf = layers.perf
frozen = layers.study.frozen
full = frozen.study.full


class Timed(full.WholeModel):
    """Read only the last replay of each timed block after synchronization."""

    def capture(self):
        self.events = {
            name: torch.cuda.Event(enable_timing=True, external=True)
            for name in perf.STAGES
        }
        self.samples = []
        return super().capture(mark=lambda name: self.events[name].record())

    def record(self):
        self.samples.append(
            [
                self.events[a].elapsed_time(self.events[b])
                for a, b in zip(perf.STAGES[:-1], perf.STAGES[1:], strict=True)
            ]
        )


def interval(arm, count):
    torch.cuda.set_rng_state(arm.rng)
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(count):
        arm.advance()
    b.record()
    b.synchronize()
    if isinstance(arm, Timed):
        arm.record()
    arm.rng = torch.cuda.get_rng_state()
    return a.elapsed_time(b) / count


def compare(control, candidate, repeats, reverse):
    groups = []
    order = ("mx", "nv")[:: -1 if reverse else 1]
    for i, seq in enumerate(perf.ORDERS):
        if i:
            time.sleep(4)
        group = {"mx": [], "nv": [], "order": seq, "before": perf.devices.observe()}
        for ch in seq:
            key = order[ch == "B"]
            group[key].append(interval(control if key == "mx" else candidate, repeats))
        group["after"] = perf.devices.observe()
        groups.append(group)
        print("BLOCK", i, control.n, candidate.n, flush=True)
    # 'mx' in the shared timer denotes the denominator. Store actual names.
    summary = perf.summarize(groups, candidate.buf.shape[0] * 512)
    if control.mode == "nv":
        for row in [summary, *groups]:
            row["prior"] = row.pop("mx")
        summary.pop("all_pass")
    print("SUMMARY", summary, flush=True)
    return {"summary": summary, "groups": groups, "repeats": repeats}


def run(size, dest, roles, audit_run=None):
    ref, digest = layers.control(size, stripe=size == 32)
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    cfg.compile = "fused"
    if (
        cfg.layout != perf.layers.Layout()
        or cfg.optimizer != "muon"
        or not cfg.fast_heads
    ):
        raise ValueError("Wrong decoder")
    m = cfg.batch * 512
    total = perf.STEPS + 16 * 16
    data = np.load(perf.job.TOKENS, mmap_mode="r")
    ids = torch.as_tensor(
        data[: total * cfg.batch * 513].astype(np.int64), device="cuda"
    ).reshape(-1, cfg.batch, 513)
    if perf.job.digest([ids[: perf.STEPS + 10]]) != ref["tokens"]:
        raise ValueError("Different data")
    solver = frozen.lt.DenseSolver()
    group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
    for shape in frozen.lt.geometry(cfg.layout):
        solver.prepare(shape, group)
    result = {
        "size": size,
        "reference": digest,
        "board": ref["board"],
        "tokens": perf.job.digest([ids]),
        "solver": list(solver.meta.values()),
        "roles": roles,
        "models": {},
        "reverse": cfg.reverse,
    }

    def init_record(arm, seed):
        # The inherited runner only reads init. Compare it to both archived
        # digests directly. The old 3k study hashes unrelated kernel sources.
        previous = json.loads(perf.batch.path(arm, seed).read_text())
        mode = {"mx": "mx", "pre": "nv"}[arm]
        expected = ref["models"][mode]["init"]
        if seed != cfg.seed or previous["init"] != expected:
            raise ValueError("Different D512 initialization reference")
        return {"init": expected}

    def build(key):
        torch.compiler.reset()
        mode = "mx" if key == "mx" else "nv"
        rewrite = NativeDraws(roles) if key == "nv" else None
        with config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            fx_graph_cache=False,
            joint_custom_pre_pass=full.BackwardDraws(cfg.layout, m),
            post_grad_custom_pre_pass=rewrite,
        ):
            runner = (Timed if audit_run else full.WholeModel)(mode, cfg, ids)
        if rewrite:
            print("COUNTS", rewrite.counts, flush=True)
            for role in ("o", "qkv", "rotary", "situ"):
                n = cfg.layout.depth if role in roles else 0
                assert rewrite.counts[role] == n, role
            result["counts"] = dict(rewrite.counts)
        gc.collect()
        torch.cuda.empty_cache()
        return runner

    def audit(key, runner):
        status = runner.finish(False)
        result["models"][key] = status
        old = ref["models"][runner.mode]
        for field in ("init", "plans", "scores", "end", "rng"):
            if json.loads(json.dumps(status[field], allow_nan=False)) != old[field]:
                raise ValueError(("Unmatched update", key, field))
        print("VERIFIED", key, runner.n, flush=True)

    with (
        rotary.deploy() if size != 8 else nullcontext(),
        rotary.prior.embedding.deploy(),
        layers.bench.layer.dispatch(*cfg.token_panel),
        layers.raster(ref),
        frozen.deploy(ref["frozen"]),
        patch.object(perf.fast, "orthogonalize", solver),
        patch.object(perf.batch, "read", init_record),
    ):
        if audit_run:
            candidate = build("nv")
            interval(candidate, perf.STEPS - perf.WARM)
            audit("nv", candidate)
        elif cfg.reverse:
            candidate, prior = build("nv"), build("prior")
        else:
            prior, candidate = build("prior"), build("nv")
        if not audit_run:
            result["vs_prior"] = compare(prior, candidate, perf.REPS, cfg.reverse)
            audit("prior", prior)
            audit("nv", candidate)
            del prior
        gc.collect()
        torch.cuda.empty_cache()
        mx = build("mx")
        interval(mx, perf.STEPS - perf.WARM)
        audit("mx", mx)
        result["vs_mx"] = compare(mx, candidate, 16, cfg.reverse)
        for key, arm in (("mx", mx), ("nv", candidate)):
            scores = torch.stack(arm.rows)
            assert (
                arm.n == total and scores.isfinite().all() and (scores[:, 2] > 0).all()
            )
            result[key] = {
                "history": scores.tolist(),
                "state": perf.job.digest(arm.tensors()),
                "rng": perf.job.digest([arm.rng]),
            }
        if audit_run:
            before = json.loads(audit_run.read_text())
            for field in (
                "reference",
                "roles",
                "board",
                "tokens",
                "counts",
                "mx",
                "nv",
            ):
                if result[field] != before[field]:
                    raise ValueError(("Instrumented replay changed", field))
            result["audit"] = frozen.digest(audit_run)
            result["phases"] = {
                key: arm.samples[1:] for key, arm in (("mx", mx), ("nv", candidate))
            }
            result["stages"] = perf.STAGES
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", type=int, choices=layers.CASES)
    p.add_argument("out", type=Path)
    p.add_argument("--roles", nargs="+", choices=("qkv", "rotary", "o", "situ"))
    p.add_argument("--audit-run", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    perf.batch.study.tail_grid.setup()
    layers.prepare()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(
            a.size,
            a.out,
            a.roles or ["o", "qkv" if a.size == 8 else "rotary", "situ"],
            a.audit_run,
        )
