"""Compare complete E128 SiTU updates with separate and optimizer-owned operands."""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.experimental_situ_eden import _SiTU
from rtx.kernels import situ_square_weights

from . import probe_situ_published_grid as grid
from .situ_adam_pack import Directional, RoutedWriter
from .situ_partner_rng import TrainingSeeds

pub = grid.pub


class Update:
    def __init__(self, initial, plan, mode, *, muon=False):
        self.muon = muon
        writer = RoutedWriter
        if muon:
            from .situ_muon_pack import MuonWriter

            writer = MuonWriter
        self.banks = [
            writer(w, i == 0, mode, width)
            for i, (w, width) in enumerate(
                zip(initial, (plan.dx_panel, plan.down_panel), strict=True)
            )
        ]
        self.step = self.banks[0].master.new_zeros(())
        self.lr = self.step.new_tensor(3e-4)
        if muon:
            self.rates = self.step.new_tensor(
                [1 - 3e-4 * 0.1, -3e-4 * 0.2 * math.sqrt(initial[1].shape[1])]
            )
        self.state = [self.step]
        for bank in self.banks:
            self.state.extend(
                [
                    bank.master,
                    bank.m,
                    *([] if muon else [bank.v]),
                    bank.outer,
                    bank.next,
                    *bank.layouts,
                ]
            )

    @torch.no_grad()
    def restore(self, initial):
        self.step.zero_()
        for bank, w in zip(self.banks, initial, strict=True):
            bank.master.copy_(w)
            bank.m.zero_()
            if not self.muon:
                bank.v.zero_()
            bank.next.copy_(w.detach().abs().amax().float().clamp_min(1e-20))
            bank.outer.copy_(
                bank.next * (1 / 1536 if bank.mode == "current" else 1 / 768)
            )
            bank.violation.zero_()
            if bank.model is not None:
                bank.model.copy_(w.detach())
            bank.encode(w)

    @torch.no_grad()
    def __call__(self, grads):
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        self.step.add_(1.0)
        if self.muon:
            for bank, g in zip(self.banks, grads, strict=True):
                bank.step(g, self.rates, clip)
            return norm
        rates = torch.stack(
            (
                clip,
                self.lr * 0.1,
                self.lr / (1.0 - 0.9**self.step),
                (1.0 - 0.95**self.step).sqrt(),
            )
        )
        for bank, g in zip(self.banks, grads, strict=True):
            bank.step(g, rates)
        return norm


def build(mode, plans, work, ref, *, muon=False):
    torch.compiler.reset()
    initial = work[0][1:3]
    start = torch.cuda.memory_allocated()
    if mode in ("mx", "square", "dynamic"):
        update = pub.Update
        if muon:
            from .compare_situ_pack_policy import CuTeUpdate

            update = CuTeUpdate
        with (
            patch.object(pub, "Update", update),
            patch.object(
                situ_square_weights,
                "StreamingSquareWeights",
                Directional
                if mode == "dynamic"
                else situ_square_weights.StreamingSquareWeights,
            ),
        ):
            run = grid.build(
                "mx" if mode == "mx" else "nv",
                plans,
                work,
                ref,
                "cute" if muon else "adamw",
                None if mode == "mx" else "registered",
            )
    else:
        (x, _, _, v), ids, inv, dy = work
        plan = plans["nv"]
        opt = Update(initial, plan, mode, muon=muon)
        gate, last = opt.banks
        # Only the shape and gradient edge are live. Neither operand is read.
        # Scalar-backed BF16 leaves avoid a full-size model or FP32 gradient.
        params = tuple(
            w.new_zeros(()).expand_as(w).detach().requires_grad_() for w in initial
        )
        assert sum(w.untyped_storage().nbytes() for w in params) == 4
        dense = plan.plan(rotation_size=16, square_weights=True)

        def fn(x, g, w, v):
            outer = torch.cat((gate.outer, last.outer))
            return _SiTU.apply(
                x,
                g,
                w,
                0.5,
                dense,
                False,
                None,
                ids,
                v,
                inv,
                "hidden",
                plan.dx_panel,
                plan.reverse_x,
                outer,
                *gate.layouts,
                *last.layouts,
            )

        graph = pub.capture(fn, (x, *params, v), dy)
        _, checks = pub.screen(graph, ref)
        f, b, y, grads = graph
        for initial_w, grad in zip(initial, grads[1:3], strict=True):
            assert (
                grad.shape == initial_w.shape
                and grad.is_contiguous()
                and grad.dtype == torch.bfloat16
            )
        for _ in range(2):
            opt(grads[1:3])
        opt.restore(initial)
        u = torch.cuda.CUDAGraph()
        with torch.cuda.graph(u, stream=torch.cuda.current_stream()):
            norm = opt(grads[1:3])
        run = pub.Run((f, b, u), (y, *grads, *opt.state), opt, norm, 0, checks)
    run.peak = torch.cuda.memory_allocated() - start
    return run


def equal(left, right):
    for i, (a, b) in enumerate(
        zip((*left.values, left.norm), (*right.values, right.norm), strict=True)
    ):
        if not torch.equal(
            a.view(torch.uint8) if a.element_size() == 1 else a,
            b.view(torch.uint8) if b.element_size() == 1 else b,
        ):
            raise AssertionError(
                (i, a.shape, a.dtype, (a.float() - b.float()).abs().max().item())
            )


def valid(run):
    for t in run.values:
        assert torch.isfinite(t.float()).all()
    if isinstance(run.opt, Update):
        for bank in run.opt.banks:
            assert not bank.violation.item()
            assert torch.equal(
                bank.next, bank.master.bfloat16().abs().amax().float().view(1)
            )


def verify(runs, work, candidates):
    args, ids, inv, dy = work
    for run in runs.values():
        run.opt.restore(args[1:3])
    for seed in (811, 812, 813):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
            ids.add_(1).remainder_(len(args[0]))
            inv.copy_(inv.roll(1, 0))
        state = None
        for name, run in runs.items():
            torch.manual_seed(seed)
            run.replay()
            valid(run)
            if isinstance(run.opt, Update):
                if state is not None:
                    assert torch.equal(state, torch.cuda.get_rng_state())
                state = torch.cuda.get_rng_state()
        for name in candidates:
            equal(runs["separate"], runs[name])
    print("verified three changed updates", flush=True)


def pair(runs, initial, base, key, reverse, traffic, *, exact=False):
    keys = (base, key)
    for k in keys:
        runs[k].opt.restore(initial)
    groups = []
    for i, order in enumerate(("AB" * 4, *pub.ORDERS)):
        if i > 1:
            time.sleep(4)
        times = {k: [] for k in keys}
        for label in order:
            k = keys[(label == "B") ^ reverse]
            torch.manual_seed(903 + i * 10 + len(times[k]))
            times[k].append(pub.clock(runs[k], 6, traffic))
        if i:
            groups.append(times)
        for k in keys:
            valid(runs[k])
        if exact or base == "separate":
            equal(runs[base], runs[key])
    return groups


def run(reverse, pressure, screen_only, *, muon=False):
    shape, base, mx = grid.registered(3)
    assert tuple(shape) == (128, 256, 4, 768, 128)
    nv = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    assert (
        nv.weights_first
        and nv.scatter_input
        and nv.dx_panel == 0
        and nv.down_panel == 384
    )
    plans = {"nv": nv, "mx": mx}
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    runs = {}
    counts = {}
    candidates = ("loop", "double", "full") if muon else ("staged", "fused")
    names = ["separate", *candidates, "dynamic", "square", "mx"]
    for mode in names[::-1] if reverse else names:
        print("build", mode, flush=True)
        seeds = TrainingSeeds
        if muon and mode != "mx":
            from .situ_backward_order import InputFirst

            seeds = InputFirst
        rewrite = seeds(("routed",), share_gradient=False)
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            runs[mode] = build(mode, plans, work, ref, muon=muon)
        counts[mode] = dict(rewrite.counts)
        assert rewrite.counts["routed"] == int(mode != "mx"), counts
        assert rewrite.counts["input_first"] == int(muon and mode != "mx"), counts
    verify(runs, work, candidates)
    initial = work[0][1:3]
    for run in runs.values():
        run.opt.restore(initial)
    traffic = (
        torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32)
        if pressure
        else None
    )
    times = {k: [] for k in names}
    for i in range(16):
        for k in names[::-1] if reverse ^ (i % 2 == 1) else names:
            torch.manual_seed(1070 + i)
            row = pub.clock(runs[k], 6, traffic)
            if i >= 6:
                times[k].append(row)
    for k in names:
        print(
            k,
            [round(median(col) * 1000, 2) for col in zip(*times[k], strict=True)],
            runs[k].peak,
            flush=True,
        )
        valid(runs[k])
    key = min(candidates, key=lambda k: median(t[3] for t in times[k]))
    paired = {}
    if not screen_only:
        for k in (
            ("mx", "square", "dynamic", "separate")
            if reverse
            else ("separate", "dynamic", "square", "mx")
        ):
            paired[k] = pair(runs, initial, k, key, reverse, traffic)
            print(
                k,
                "vs",
                key,
                [
                    round(median(t[3] for t in g[k]) / median(t[3] for t in g[key]), 4)
                    for g in paired[k]
                ],
                flush=True,
            )
    return {
        "shape": shape,
        "nv": asdict(nv),
        "mx": mx.to_dict(),
        "optimizer": "muon" if muon else "adamw",
        "torch": str(torch.__version__),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "sweep_mib": 256 if pressure else 0,
        "counts": counts,
        "checks": {k: r.checks for k, r in runs.items()},
        "resident_bytes": {k: r.peak for k, r in runs.items()},
        "screen_ms": times,
        "winner": key,
        "pairs": paired,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--muon", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pressure", action="store_true")
    p.add_argument("--screen-only", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse, a.pressure, a.screen_only, muon=a.muon)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
