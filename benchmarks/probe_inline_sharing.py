"""Share a dense SiTU input scan or a packed operand with the inline expert CTA."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_eden import _Plan
from rtx._frozen_situ import ForwardPlan, FrozenNV, FrozenShared
from rtx.experimental_situ_eden import _alloc
from rtx.kernels.mxfp8_moe_token_reduce import compile_token_reduce
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_inline import SharedPack, SharedScan
from rtx.kernels.situ_short_input import ShortInput

from .compare_situ_inline_gate import ORDERS, capture, inputs, measure


def combined(bank, shared, dense, x, ids, v, inv, kind, k, warps, stages):
    n, d = x.shape
    e, c = ids.shape
    assert n in (128, 512, 1024) and d == 768 and c in (4, 16, 32)
    if kind == "separate":
        plan = ForwardPlan(f"inline_16_{k}_{warps}_{stages}")
        return (bank(x, ids, v, inv, plan) + shared._run(x, dense).float()).bfloat16()
    peaks = Peaks(d, 128, d, 0.5, False, True, fixed_weight_scale=True, frozen=True)
    q, s = _alloc(x, n, d)
    r = x.new_empty(n, dtype=torch.float32)
    partial = torch.empty_like(r)
    f = x.new_empty((2, 4), dtype=torch.float32)
    launch(ShortInput(peaks, n), n, d, x, r, partial, q, s, f, bank.outer, shared.outer)
    stride = max(c, 16)
    tmp = x.new_empty((e * stride, d))
    out = x.new_empty((n, d), dtype=torch.float32)
    cls, values = (SharedScan, (x,)) if kind == "scan" else (SharedPack, (q, s))
    op = cls(d, n, 4, c, False, 16, k, warps, stages)
    launch(
        op,
        e,
        d,
        *values,
        r,
        partial if n <= 512 else f[0],
        bank.g,
        bank.sg,
        bank.outer,
        ids,
        inv,
        bank.b,
        bank.sb,
        tmp,
    )
    compile_token_reduce(n, d, e, c, 4, 128, "combine", stride)(
        tmp, ids, inv, v, tmp, out, v
    )
    extra = shared._project(q, s, r, f[1], dense.gate, dense.tile, dense.k128)
    return (out + extra.float()).bfloat16()


@torch.inference_mode()
def run(n, reverse):
    (x, gu, w, v), ids, inv, _ = inputs((128, n // 32, 4, 768, 128))
    bank = FrozenNV(gu, w)
    shared = FrozenShared(
        torch.randn(1024, 768, device=x.device).mul_(0.02).bfloat16(),
        torch.randn(768, 512, device=x.device).mul_(0.02).bfloat16(),
    )
    dense = _Plan("tma", "64x128" if n == 1024 else "64x64", False)
    args = bank, shared, dense, x, ids, v, inv
    plans = [
        (name, 256, 16, b) for name in ("separate", "scan", "pack") for b in (1, 2)
    ]
    plans.extend(("pack", 128, 8, b) for b in (1, 2, 3))
    graphs = {}
    for spec in reversed(plans) if reverse else plans:
        name = "_".join(map(str, spec))
        print(n, name, flush=True)
        graphs[name] = capture(combined, *args, *spec, copies=4)
    for scale in (0.0, 1e-4, 3.0, 1.0):
        x.normal_(std=scale)
        v.uniform_()
        ids.add_(1).remainder_(n)
        inv.copy_(inv.roll(1, 0))
        ref = (bank(x, ids, v, inv) + shared._run(x, dense).float()).bfloat16()
        for key, (graph, y) in graphs.items():
            graph.replay()
            torch.testing.assert_close(
                y, ref, rtol=0, atol=0, msg=lambda m, key=key: key + " " + m
            )
    times = {k: [] for k in graphs}
    rng = random.Random(711)
    for j in range(11):
        for key in rng.sample(list(graphs), len(graphs)):
            val = measure(graphs[key][0], 64) / 4
            if j:
                times[key].append(val)
    print(n, {k: round(median(v), 2) for k, v in times.items()}, flush=True)
    chosen = {
        kind: min(
            (k for k in times if k.startswith(kind)), key=lambda k: median(times[k])
        )
        for kind in ("separate", "scan", "pack")
    }
    return {"us": times, "selected": chosen, "groups": []}, (
        args,
        {k: graphs[v] for k, v in chosen.items()},
    )


@torch.inference_mode()
def pair(results, live, reverse):
    for j, order in enumerate(ORDERS):
        if j:
            time.sleep(4)
        if reverse:
            order = order.translate(str.maketrans("AB", "BA"))
        for n, (params, graphs) in live.items():
            bank, shared, dense, x, ids, v, inv = params
            x.normal_()
            v.uniform_()
            ids.add_(1).remainder_(n)
            inv.copy_(inv.roll(1, 0))
            ref = (bank(x, ids, v, inv) + shared._run(x, dense).float()).bfloat16()
            for graph, y in graphs.values():
                graph.replay()
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
            group = {"order": order}
            for kind in ("scan", "pack") if j % 2 == 0 else ("pack", "scan"):
                group[kind] = [
                    measure(graphs["separate" if side == "A" else kind][0], 64) / 4
                    for side in order
                ]
            results["rows"][n]["groups"].append(group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = {
            "torch": str(torch.__version__),
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "reverse": a.reverse,
            "rows": {},
        }
        live = {}
        for n in (128, 512, 1024) if a.reverse else (1024, 512, 128):
            results["rows"][n], live[n] = run(n, a.reverse)
            a.output.write_text(json.dumps(results, indent=2, allow_nan=False))
        pair(results, live, a.reverse)
        a.output.write_text(json.dumps(results, indent=2, allow_nan=False))
