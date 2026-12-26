"""Check paired bank preparation and time complete H128 layers."""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import _peaks
from rtx.experimental_situ_moe import (
    SiTUExpertSchedule,
    _overlap_square,
    _square_weights,
)

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_pack_tiles import registered_tiles
from .compare_situ_step import dynamic, schedules


def original(x, g, w, dx, panel):
    e = g.shape[0]
    g, w = g.flatten(0, 1), w.flatten(0, 1)
    r, _, f = _peaks(x, g, w, 0.5, True, e)
    return [
        r,
        f,
        *_square_weights(g, f[1:2], e, True, True, dx),
        *_square_weights(w, f[3:], e, False, True, panel),
    ]


def choices():
    return {
        f"{bank}{int(late)}_{size}": (bank == "g", late, size)
        for bank in ("g", "d")
        for late in (True, False)
        for size in (1024, 2048)
    }


def run(idx):
    shape, plans = schedules(idx, wide=True)
    xt, zt = registered_tiles(idx)
    plan = replace(
        plans["nv"],
        grouped_scales=True,
        gate="register" if idx == 5 else plans["nv"].gate,
        x_tile=xt,
        z_tile=zt,
        scatter_dy=True,
        dy_tile="64x64x256",
    )
    args, _, _, _ = inputs(shape)
    data = tuple(a.detach() for a in args[:3])
    dx = plan.dx_panel or 0
    panel = plan.down_panel
    cfg = choices()
    graphs = {}
    tensors = {}
    for name in ("base", *cfg):

        def f(name=name):
            if name == "base":
                return original(*data, dx, panel)
            return _overlap_square(*data, dx, panel, *cfg[name], True)

        f()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=torch.cuda.current_stream()):
            tensors[name] = f()
        graphs[name] = gr
        print(name, flush=True)
    for seed, std in enumerate([0.0, 1e-23, 0.02, 1.0]):
        torch.manual_seed(seed + 325)
        for tensor in data:
            tensor.normal_(std=std)
        for key, gr in graphs.items():
            for t in tensors[key]:
                t.view(torch.uint8).fill_(165 if key == "base" else 90)
            gr.replay()
            for j, (a, b) in enumerate(zip(tensors[key], tensors["base"], strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(
                        (
                            idx,
                            key,
                            j,
                            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item(),
                        )
                    )
    rng = random.Random(414)
    events = []
    samples = {key: [] for key in graphs}
    for i in range(14):
        for name in rng.sample(list(graphs), len(graphs)):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(16):
                graphs[name].replay()
            b.record()
            if i >= 2:
                events.append((name, a, b))
    torch.cuda.synchronize()
    for key, a, b in events:
        samples[key].append(a.elapsed_time(b) * 1000 / 16)
    print(idx, {k: round(median(t), 2) for k, t in samples.items()}, flush=True)
    row = {"shape": shape, "plan": asdict(plan), "samples": samples}
    return row


def compare(idx, locked, winner=None):
    shape, plans = schedules(idx, wide=True)
    xt, zt = registered_tiles(idx)
    plan = replace(
        plans["nv"],
        grouped_scales=True,
        gate="register" if idx == 5 else plans["nv"].gate,
        x_tile=xt,
        z_tile=zt,
        scatter_dy=True,
        dy_tile="64x64x256",
    )
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    checks = {}
    variants = ["g1_2048", "d1_2048"]
    if locked:
        variants = ["d1_2048" if idx == 3 else "g1_2048"]
    if winner:
        selected = next(
            item["config"]
            for item in json.loads(winner.read_text())
            if item["shape"] == list(shape)
        )
        plan = replace(
            plan, weights_first=True, overlap_scan="down" if idx == 3 else "gate"
        )
        variants = ["tuned"]

    def variant(label):
        if label == "tuned":
            return SiTUExpertSchedule(**selected)
        return replace(
            plan,
            weights_first=True,
            overlap_scan=""
            if label == "early"
            else "gate"
            if label == "g1_2048"
            else "down",
        )

    controls = ["base"] if plan.weights_first else ["base", "early"]
    for label in (*controls, *variants, "mx"):

        def layer(x, g, w, v, label=label):
            if label == "mx":
                return dynamic("mx", plans["mx"], x, g, w, (ids, v, inv))
            if label == "base":
                return dynamic("nv", plan, x, g, w, (ids, v, inv))
            return dynamic("nv", variant(label), x, g, w, (ids, v, inv))

        torch.compiler.reset()
        graphs[label] = capture(layer, args, dy)
    for label in [*graphs, *reversed(graphs)]:
        checks.setdefault(label, []).append(screen(graphs[label], ref))
        print(idx, label, checks[label][-1][0], flush=True)
    for seed in [671, 672, 673]:
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        for key in [*controls, *variants]:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "base":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["base"][2:], rtol=0, atol=0
                )
    choice = min(variants, key=lambda k: sum(t[0][0] for t in checks[k]))
    pairs = {}
    control = min(controls, key=lambda k: sum(t[0][0] for t in checks[k]))
    for arm in (control, "mx"):
        pair = measure({"mx": graphs[arm], "nv": graphs[choice]}, ("mx", "nv"), 12)
        ratios, gain = speed(pair["groups"])
        pairs[arm] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, choice, arm, gain, flush=True)
    return dict(
        shape=shape,
        nv=asdict(variant(choice)),
        mx=plans["mx"].to_dict(),
        checks=checks,
        choice=choice,
        incumbent=pairs[control],
        control=control,
        locked=locked,
        registered=True,
        **pairs["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--locked", action="store_true")
    modes.add_argument("--full", action="store_true")
    modes.add_argument("--winner", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in a.indices:
            rows.append(
                compare(idx, a.locked, a.winner)
                if a.full or a.locked or a.winner
                else run(idx)
            )
            a.out.write_text(json.dumps(rows, allow_nan=False, indent=1) + "\n")
