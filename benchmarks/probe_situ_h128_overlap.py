"""Test scheduling shared SiTU alongside real routing in a training graph.

Only the scheduling differs within a pair. Both use separate fullgraph regions
for the shared and routed branches. These measurements exclude the optimizer.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts
from rtx.experimental_situ_eden import situ_eden
from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_published_model as model
from .compare_fused_situ_eden import measure
from .report_situ_h128_dx import ROOT, load


def branches(bank):
    def routed(x):
        route = bank.router(x)
        if bank.publish:
            out = published_situ_experts(
                x,
                bank.gate_up,
                bank.down,
                route,
                (bank.gu_peak, bank.down_peak),
                schedule=bank.plan,
                reverse=bank.reverse,
                graph_cast=True,
            )
        else:
            out = saved_situ_experts(x, bank.gate_up, bank.down, route, config=bank.cfg)
        return out, *route

    def shared(x):
        args = x, bank.shared_gate_up, bank.shared_down
        if bank.publish:
            return situ_eden(*args, schedule=bank.shared_schedule, rotation_size=16)
        return saved_situ(*args, gate_tile=bank.shared_gate_tile)

    return tuple(
        torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for fn in (routed, shared)
    )


def capture(fns, x, dy, params, overlap):
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()
    route, shared = fns

    def forward():
        if overlap:
            side.wait_stream(main)
        y, *meta = route(x)
        if overlap:
            with torch.cuda.stream(side):
                z = shared(x)
            main.wait_stream(side)
        else:
            z = shared(x)
        return (y + z.float()).bfloat16(), *meta

    def backward(y):
        grads = torch.autograd.grad(y, (x, *params), dy)
        if overlap:
            main.wait_stream(side)
        return grads

    for _ in range(3):
        backward(forward()[0])
    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, stream=main):
        out = forward()
    with torch.cuda.graph(bwd, stream=main):
        grads = backward(out[0])
    return fwd, bwd, out, grads


def validate(arms, x, dy):
    for seed in (711, 991):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            dy.normal_(std=0.025)
        states = []
        before = torch.cuda.get_rng_state()
        for f, b, out, grad in arms.values():
            torch.cuda.set_rng_state(before)
            f.replay()
            b.replay()
            states.append(torch.cuda.get_rng_state())
            if any(not torch.isfinite(t).all() for t in (*out, *grad)):
                raise ValueError("Nonfinite graph result")
        if not states[0].equal(states[1]):
            raise ValueError("Changed RNG")
        for name, a, b in zip(
            ("forward", "backward"),
            arms["serial"][2:],
            arms["parallel"][2:],
            strict=True,
        ):
            for i, (u, v) in enumerate(zip(a, b, strict=True)):
                if not u.equal(v):
                    raise ValueError(
                        (name, i, "changed", float((u - v).float().abs().max()))
                    )
    return len(arms["serial"][3])


def audit(measured, reverse):
    labels = ("parallel", "serial") if reverse else ("serial", "parallel")
    ratios = []
    if measured["replays_per_sample"] != 12:
        raise ValueError("Wrong timing batch")
    for order, group in zip(model.ORDERS, measured["groups"], strict=True):
        if [s[0] for s in group] != [labels[c == "B"] for c in order]:
            raise ValueError("Wrong execution order")
        for _, f, b, joint in group:
            if (
                not all(t > 0 and isfinite(t) for t in (f, b, joint))
                or abs(joint - f - b) > 1e-4
            ):
                raise ValueError("Invalid event times")
        ratios.append(
            [
                median(v[i] for v in group if v[0] == "serial")
                / median(v[i] for v in group if v[0] == "parallel")
                for i in (1, 2, 3)
            ]
        )
    for label in labels:
        values = [v for group in measured["groups"] for v in group if v[0] == label]
        if [median(v[i] for v in values) for i in (1, 2, 3)] != measured["ms"][label]:
            raise ValueError("Incorrect aggregate times")
    return ratios


def probe(ref, arm):
    torch.compiler.reset()
    e, _, _, d, _ = ref["bank"]
    cfg = SimpleNamespace(
        seed=ref["seed"],
        experts=e,
        wide=True,
        depth=ref["depth"],
        seq=ref["seq"],
        batch=ref["tokens"] // ref["seq"],
        scale_pool=True,
        down_panel=128,
        dx_panel=128,
        graph_cast=True,
        token_stripe=True,
        tuning=ref["selected"],
    )
    bank = model.build(cfg, arm).layers[0].mlp
    if arm == "publish":
        assert bank.plan == type(bank.plan)(**ref["nv"])
    torch.manual_seed(733)
    x = torch.randn(
        ref["tokens"], d, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    dy = torch.randn_like(x)
    fns = branches(bank)
    labels = ("serial", "parallel")
    if ref["reverse"]:
        labels = labels[::-1]
    arms = {
        label: capture(fns, x, dy, tuple(bank.parameters()), label == "parallel")
        for label in labels
    }
    count = validate(arms, x, dy)
    measured = measure(arms, labels, 12)
    assert validate(arms, x, dy) == count
    ratios = audit(measured, ref["reverse"])
    print(arm, "ratios", ratios, flush=True)
    return {**measured, "ratios": ratios, "gradients": count}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experts", type=int, choices=(64, 128))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    model.settings()
    ref = load(ROOT / f"hdxorder{a.experts}.json")
    if a.out.exists():
        raise FileExistsError(a.out)
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    result = {
        k: ref[k]
        for k in (
            "device",
            "torch",
            "bank",
            "tokens",
            "reverse",
            "seed",
            "selected",
            "nv",
        )
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in ("publish", "mx"):
            result[arm] = probe(ref, arm)
            # A failed second precision should leave a recoverable first arm.
            with a.out.with_suffix(f".{arm}.json").open("x") as f:
                json.dump(result[arm], f, allow_nan=False)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
