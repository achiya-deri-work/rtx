"""Standalone H256 screen outside routing and optimizer updates.

Measure forward, backward and a separate BF16 refresh. The dual refresh
uses existing outer scales. Compare complete updates in packed_recovery.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from rtx.optim._experts import Pair
from rtx.optim._tuning import _measure

from .compare_situ_experts import sample


def make(args, mode):
    _, g, w, _ = args
    unit = Pair(g, w, "eden_experts")
    unit.configure(
        SimpleNamespace(
            situ_rotation_size=128 if mode == "base" else 16,
            situ_route_gradient="output" if mode == "base" else "hidden",
            situ_fixed_weight_scale=False,
            situ_square_weights=False,
        )
    )
    if mode == "dual":
        from rtx.optim._publication import Group

        unit.group = Group([(p, p.detach().float()) for p in (g, w)], False)
        unit.plan = unit.delayed_plan()
        unit.data = unit.group.operands(0)
        return unit
    if mode != "base":
        unit.plan = replace(
            unit.plan,
            adjoint="strips_wide",
            scatter_input=True,
            weights_first=True,
            down_panel=128,
            packed_gather=True,
            down_peaks=True,
        )
    unit.data = unit.pack(g.detach(), w.detach())
    return unit


def numerics():
    from rtx.experimental_situ_eden import _alloc
    from rtx.kernels.expert_publication import Directional
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_square_weights import SquareWeights

    from .compare_situ_mx import oracle
    from .prefill_e128_row import decode

    def error(y, ref):
        return ((y.float().reshape_as(ref) - ref.float()).norm() / ref.float().norm()).item()

    torch.manual_seed(711)
    x = torch.empty((8, 768, 128), device="cuda", dtype=torch.bfloat16)
    torch.nn.init.trunc_normal_(x, std=0.02, a=-0.04, b=0.04)
    outer = x.abs().amax().float().reshape(1) / 768
    a, b = _alloc(x, 8 * 768, 128), _alloc(x, 8 * 128, 768)
    result = {}
    for op in SquareWeights, Directional:
        launch(op(768, 128, False, True, 0), 8 * 768, 128, x, outer, *a, *b)
        f = decode(*a, outer).view_as(x)
        t = decode(*b, outer).view_as(x.mT)
        result[op.__name__] = [error(f, x), error(t, x.mT), torch.equal(f, t.mT)]
    args, ids, inv, dy = sample(8, 256, 4, 512, 256)
    ref = oracle(args, ids, inv, dy)
    for mode in ("base", "row", "dual"):
        unit = make(args, mode)
        torch.manual_seed(714)
        y = unit._routed(args[0], unit.plan, (ids, args[-1], inv))
        obs = y, *torch.autograd.grad(y, args, dy)
        result[mode] = [error(a, b) for a, b in zip(obs, ref, strict=True)]
    return result


def profile(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
    us = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            us[e.name] = us.get(e.name, 0) + e.device_time_total / 4
    return sorted(us.items(), key=lambda v: -v[1])


def bench(shape, modes, output):
    args, ids, inv, dy = sample(*shape)
    x, g, w, v = args
    records = {}
    for mode in modes:
        unit = make(args, mode)
        route = ids, v, inv

        def forward(unit=unit, route=route):
            return unit._routed(x, unit.plan, route)

        def publish(unit=unit, mode=mode):
            if mode == "dual":
                for p, bank in unit.group.writers:
                    bank.encode(p.detach())
                return
            if not unit.publish(g.detach(), w.detach()):
                for dst, src in zip(unit.data, unit.pack(g.detach(), w.detach()), strict=True):
                    dst.view(torch.uint8).copy_(src.view(torch.uint8))

        torch.manual_seed(714)
        y = forward()
        grads = torch.autograd.grad(y, args, dy)
        assert all(t.isfinite().all() for t in (y, *grads))
        publish()
        f, b, p = [torch.cuda.CUDAGraph() for _ in range(3)]
        with torch.cuda.graph(f, stream=torch.cuda.current_stream()):
            y = forward()
        f.replay()
        with torch.cuda.graph(b, stream=torch.cuda.current_stream()):
            gs = torch.autograd.grad(y, args, dy)
        with torch.cuda.graph(p, stream=torch.cuda.current_stream()):
            publish()
        p.replay()
        f.replay()
        b.replay()
        assert all(t.isfinite().all() for t in (y, *gs))
        phases = [_measure(z.replay, 7) for z in (f, b, p)]
        print(mode, phases, flush=True)
        records[mode] = {"us": phases, "bwd": profile(b.replay)}
        output.write_text(json.dumps(records))


def compare_panels(capacity):
    """Replay the four directional E100 schedules with shared weights and route."""
    from .compare_situ_backward import ORDERS, capture

    args, ids, inv, dy = sample(100, capacity, 4, 1024, 256)
    dy = dy.bfloat16()  # Hold the captured upstream buffer through all replays.
    unit = make(args, "dual")
    unit.save_tokens = True
    for p, bank in unit.group.writers:
        bank.encode(p.detach())
    parent = replace(unit.plan, adjoint="paired_wide", half_panel=True, dy_tile="64x64x128_stripe64")
    plans = {
        "A": parent,
        "B": replace(parent, adjoint="paired_panel", x_tile="64x64x256"),
        "C": replace(parent, adjoint="paired_panel"),
        "D": replace(parent, x_tile="64x64x256"),
    }
    arms = {}
    for name, plan in plans.items():
        def forward(x, gu, down, weights, plan=plan):
            return unit._routed(x, plan, (ids, weights, inv))

        arms[name] = capture(forward, args, dy)

    samples = {name: [] for name in arms}
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        rng = torch.cuda.get_rng_state()
        for name, (f, b, y, grads) in arms.items():
            torch.cuda.set_rng_state(rng)
            f.replay()
            b.replay()
            result = y, *grads, torch.cuda.get_rng_state()
            if name == "A":
                assert all(t.isfinite().all() for t in (y, *grads))
                reference = [t.clone() for t in result]
            else:
                assert all(torch.equal(x, z) for x, z in zip(reference, result, strict=True)), name
        for name in ("DC" if i % 2 else "CD") + order:
            f, b = arms[name][:2]
            f.replay()
            b.replay()
            samples[name].append([_measure(g.replay, 3, 4) for g in (f, b)])
    return {"capacity": capacity, "plans": {k: repr(p) for k, p in plans.items()}, "us": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("shape", choices=("303", "1b", "numerics"))
    parser.add_argument("modes", nargs="*", choices=("base", "row", "dual"))
    parser.add_argument(
        "--panels", type=int, choices=(512, 1024, 1536, 2048),
        help="Slots per expert for the compiled 1b dual panel comparison",
    )
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        if a.panels:
            if a.shape != "1b" or a.modes != ["dual"]:
                parser.error("--panels requires 1b dual")
            a.output.write_text(json.dumps(compare_panels(a.panels)))
        elif a.shape == "numerics":
            a.output.write_text(json.dumps(numerics()))
        else:
            bench(
                (60, 1024, 4, 768, 256) if a.shape == "303" else (100, 512, 4, 1024, 256),
                a.modes or ("base", "row", "dual"),
                a.output,
            )
