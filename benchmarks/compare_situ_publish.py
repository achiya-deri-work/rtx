"""H128 one-microbatch experts with exact current scales from optimizer writes."""

import argparse
import gc
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.experimental_situ_step import (
    _apply,
    _pack_nv,
    _published_peaks,
    _update_factors,
    _weight_factors,
)
from rtx.kernels.expert_adamw import ExpertAdamW
from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

from .compare_situ_backward import ORDERS
from .compare_situ_mx import capture, inputs, oracle, screen
from .compare_situ_step import dynamic, schedules
from .g2detr_grouped_muon import _batched_zeropower
from .score_nvfp4_goal import quantile


def summaries(weights, compact=False):
    if compact:
        return torch.cat(
            [p.detach().view(-1, 1024).abs().amax(1).float() for p in weights]
        )
    return tuple(p.detach().view(-1, 128).abs().amax(1) for p in weights)


def factors(peaks):
    if isinstance(peaks, torch.Tensor):
        return _update_factors(peaks)
    return (
        torch.stack([p.amax() for p in peaks]).float().clamp_min_(1e-20).mul_(1 / 1536)
    )


def published(x, gu, down, route, plan, peaks, joint=False):
    with torch.no_grad():
        if joint:
            packed = _published_peaks(
                x, *peaks, gu.shape[0], torch.compiler.is_compiling()
            )
        else:
            packed = _pack_nv(
                gu.flatten(0, 1), down.flatten(0, 1), gu.shape[0], plan, factors(peaks)
            )
    return _apply(x, gu, down, route, plan, packed)


class Update:
    def __init__(self, params, optimizer, collect, compact=False):
        self.params = params
        self.optimizer = optimizer
        self.collect = collect
        self.masters = [p.detach().float() for p in params]
        self.compact = compact and collect
        self.peaks = summaries(params, self.compact) if collect else ()
        self.banks = (
            self.peaks.split([p.numel() // 1024 for p in params])
            if self.compact
            else self.peaks
        )
        self.first = [torch.zeros_like(m) for m in self.masters]
        self.step = self.masters[0].new_zeros(())
        self.second = (
            [torch.zeros_like(m) for m in self.masters] if optimizer == "adamw" else []
        )
        self.state = [*self.masters, *self.first, *self.second, self.step]
        lr = 3e-4
        self.lr = self.step.new_tensor(lr)
        self.rates = self.step.new_tensor(
            [1 - lr * 0.1, -lr * 0.2 * math.sqrt(params[1].shape[1])]
        )

    @torch.no_grad()
    def restore(self, initial):
        for p, m, src in zip(self.params, self.masters, initial, strict=True):
            p.copy_(src)
            m.copy_(src)
        for t in [*self.first, *self.second, self.step]:
            t.zero_()
        if self.compact:
            self.peaks.copy_(summaries(self.params, True))
        elif self.collect:
            for q, src in zip(self.peaks, summaries(self.params), strict=True):
                q.copy_(src)

    @torch.no_grad()
    def __call__(self, grads):
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        self.step.add_(1.0)
        if self.optimizer == "adamw":
            scalars = torch.stack(
                (
                    clip,
                    self.lr * 0.1,
                    self.lr / (1.0 - 0.9**self.step),
                    (1.0 - 0.95**self.step).sqrt(),
                )
            )
        for i, (p, m, g, first) in enumerate(
            zip(self.params, self.masters, grads, self.first, strict=True)
        ):
            n = p.numel()
            assert (
                n % 1024 == 0
                and g.is_contiguous()
                and g.dtype == torch.bfloat16
                and g.data_ptr() % 8 == 0
            )
            if self.optimizer == "adamw":
                launch(
                    ExpertAdamW(collect_peaks=self.collect, compact_peaks=self.compact),
                    n,
                    1,
                    m,
                    g,
                    first,
                    self.second[i],
                    p,
                    scalars,
                    *self.banks[i : i + 1],
                )
            else:
                look = torch.empty_like(g)
                launch(FullMomentum(), n, 1, first, g, clip, look)
                matrices = look.view(-1, 128, p.shape[-1]) if i == 0 else look
                delta = _batched_zeropower(matrices, (3.4445, -4.775, 2.0315), 5, 1e-7)
                peak = self.banks[i] if self.collect else p.new_empty(0)
                launch(
                    FullPublish(self.collect, self.compact),
                    n,
                    1,
                    m,
                    delta.contiguous(),
                    p,
                    peak,
                    self.rates,
                )
        return norm


@dataclass
class Run:
    graphs: tuple
    values: tuple
    opt: Update
    norm: torch.Tensor
    peak: int
    checks: list

    def replay(self):
        for graph in self.graphs:
            graph.replay()


def build(key, plans, work, ref, optimizer, compact, joint=False):
    args, ids, inv, dy = work
    x, g, w, v = args
    params = [t.detach().clone().requires_grad_() for t in (g, w)]
    arm = "mx" if key == "mx" else "nv"
    plan = plans[arm]
    opt = Update(params, optimizer, key == "publish", compact)

    def fn(x, gu, down, v):
        if opt.collect:
            return published(x, gu, down, (ids, v, inv), plan, opt.peaks, joint)
        return dynamic(arm, plan, x, gu, down, (ids, v, inv))

    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f, b, y, grads = capture(fn, (x, *params, v), dy)
    ms, checks = screen((f, b, y, grads), ref)
    for _ in range(2):
        opt(grads[1:3])
    opt.restore((g, w))
    u = torch.cuda.CUDAGraph()
    with torch.cuda.graph(u, stream=torch.cuda.current_stream()):
        norm = opt(grads[1:3])
    peak = torch.cuda.max_memory_allocated() - base
    print(optimizer, key, "screen", ms, flush=True)
    return Run((f, b, u), (y, *grads, *params, *opt.state), opt, norm, peak, checks)


def check(runs, work):
    args, ids, inv, dy = work
    for seed in (811, 812, 813):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
            ids.add_(1).remainder_(len(args[0]))
            inv.copy_(inv.roll(1, 0))
        for key, run in runs.items():
            torch.manual_seed(seed)
            run.replay()
            if key == "nv":
                state = torch.cuda.get_rng_state()
            if key == "publish":
                if not torch.equal(state, torch.cuda.get_rng_state()):
                    raise ValueError("Changed RNG")
                for a, b in zip(
                    (*run.values, run.norm),
                    (*runs["nv"].values, runs["nv"].norm),
                    strict=True,
                ):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(
                    run.opt.peaks,
                    summaries(run.opt.params, run.opt.compact),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    factors(run.opt.peaks),
                    _weight_factors(*run.opt.params),
                    rtol=0,
                    atol=0,
                )
            for p, m, initial in zip(
                run.opt.params, run.opt.masters, args[1:3], strict=True
            ):
                assert torch.equal(p, m.bfloat16()) and not torch.equal(p, initial)
    print("exact after three updates", flush=True)


def clock(run, repeats, traffic=None):
    events = [
        [torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(repeats)
    ]
    for batch in events:
        if traffic is not None:
            # Pressure L2 between the optimizer and forward, as intervening
            # layers would. Both reads and writes are outside the event span.
            traffic.add_(1.0)
        batch[0].record()
        for event, g in zip(batch[1:], run.graphs, strict=True):
            g.replay()
            event.record()
    events[-1][-1].synchronize()
    return [
        sum(row[i].elapsed_time(row[j]) for row in events) / repeats
        for i, j in ((0, 1), (1, 2), (2, 3), (0, 3))
    ]


def measure(runs, left, initial, repeats, traffic=None):
    keys = (left, "publish")
    for key in keys:
        runs[key].opt.restore(initial)
    groups = []
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        times = {a: [] for a in keys}
        for label in order:
            key = keys[int(label == "B")]
            torch.manual_seed(903 + i * 10 + len(times[key]))
            times[key].append(clock(runs[key], repeats, traffic))
        if i:
            groups.append(times)
    for key in keys:
        run = runs[key]
        assert all(torch.isfinite(t).all() for t in (*run.values, run.norm))
    if left == "nv":
        for a, b in zip(runs["nv"].values, runs["publish"].values, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    ratios = [
        [
            median(x[j] for x in group[left]) / median(x[j] for x in group["publish"])
            for j in range(4)
        ]
        for group in groups
    ]
    gain = [1 / median(1 / r for r in col) for col in zip(*ratios, strict=True)]
    print(left, "/ publish", gain, flush=True)
    return {
        "groups": groups,
        "ratios": ratios,
        "speedup": gain,
        "ms": {
            k: [
                [
                    quantile([x[j] for g in groups for x in g[k]], p)
                    for p in (0.5, 0.95, 0.99)
                ]
                for j in range(4)
            ]
            for k in keys
        },
    }


@contextmanager
def gate_schedule(unroll):
    """Keep both NVFP4 graphs on the same gate schedule in this process."""
    if unroll is None:
        yield
        return
    from rtx.kernels import situ_eden

    original = situ_eden.schedule

    def schedule(mode, warps=8):
        cfg = original(mode, warps)
        if mode == "gate_tma_row":
            return replace(cfg, k_tile_unroll=unroll)
        return cfg

    situ_eden.compile_fused.cache_clear()
    try:
        with patch.object(situ_eden, "schedule", schedule):
            yield
    finally:
        situ_eden.compile_fused.cache_clear()


def compare(
    idx,
    optimizer,
    repeats,
    compact,
    joint,
    unroll=None,
    weights_first=False,
    pressure=False,
):
    shape, plans = schedules(idx, wide=True)
    plans["nv"] = replace(plans["nv"], grouped_scales=True)
    if weights_first:
        plans["nv"] = replace(plans["nv"], weights_first=True)
    print(shape, flush=True)
    work = inputs(shape)
    ref = oracle(*work)
    runs = {}
    with gate_schedule(unroll):
        for key in ("nv", "publish", "mx"):
            torch.compiler.reset()
            runs[key] = build(key, plans, work, ref, optimizer, compact, joint)
    check(runs, work)
    result = {
        "shape": shape,
        "optimizer": optimizer,
        "repeats": repeats,
        "nv": asdict(plans["nv"]),
        "mx": plans["mx"].to_dict(),
        "checks": {k: r.checks for k, r in runs.items()},
        "capture_extra_bytes": {k: r.peak for k, r in runs.items()},
        "compact": compact,
        "joint": joint,
        "gate_unroll": unroll,
        "summary_bytes": sum(p.nbytes for p in runs["publish"].opt.banks),
    }
    traffic = (
        torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32)
        if pressure
        else None
    )
    result["intervening_bytes"] = traffic.nbytes if pressure else 0
    for left in ("nv", "mx"):
        result[left + "_vs_publish"] = measure(
            runs, left, work[0][1:3], repeats, traffic
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("optimizer", choices=("adamw", "muon"))
    parser.add_argument("indices", type=int, nargs="+")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compact", action="store_true")
    modes.add_argument("--joint", action="store_true")
    parser.add_argument("--gate-unroll", type=int, choices=(1, 2, 4))
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--weights-first", action="store_true")
    parser.add_argument("--repeats", type=int, default=6)
    a = parser.parse_args()
    if a.out.exists() or a.repeats <= 0:
        parser.error("Use fresh output and positive repeat count")
    data = {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "phases": ["forward", "backward", "optimizer", "update"],
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            gc.collect()
            data["rows"].append(
                compare(
                    idx,
                    a.optimizer,
                    a.repeats,
                    a.compact,
                    a.joint,
                    a.gate_unroll,
                    a.weights_first,
                    a.pressure,
                )
            )
            a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
