"""Full MXFP8 vs NVFP4 SiTU. Time held-out pairs after equal graph screens."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from rtx.autotune.pingpong import experts
from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts
from rtx.experimental_situ_eden import SiTUSchedule, situ_eden
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts
from rtx.models.decoder import situ_glu
from rtx.moe import DEFAULT_MOE_CONFIG

from .compare_fused_situ_eden import measure
from .compare_situ_backward import ORDERS, capture
from .compare_situ_experts import sample


def cases(kind):
    if kind == "dense":
        return [
            (tuple(r["shape"]), r["config"])
            for r in json.loads(Path("docs/dense_situ_peaks/selected.json").read_text())
        ]
    plans = {}
    for rev in ("presigned", "compact"):
        for r in json.loads(
            Path(f"docs/situ_experts/backward/{rev}/timings.json").read_text()
        )["rows"]:
            plans[tuple(r["shape"])] = r["plan"]
    for r in json.loads(Path("docs/situ_experts/backward/adjoint/mx.json").read_text())[
        "rows"
    ]:
        if r["shape"][-1] == 256:
            plans[tuple(r["shape"])] = {**r["plan"], "expert_width": 256}
    return list(plans.items())


def inputs(shape):
    if len(shape) == 5:
        return sample(*shape)
    torch.manual_seed(713)
    m, d, h = shape

    def rand(rows, cols, std):
        return torch.randn(rows, cols, device="cuda").mul_(std).bfloat16()

    args = [
        t.requires_grad_()
        for t in (rand(m, d, 1), rand(2 * h, d, 0.02), rand(d, h, 0.02))
    ]
    return args, None, None, rand(m, d, 0.01)


def oracle(args, ids, inv, dy):
    x, g, w, *v = args
    a = x.float() if ids is None else x.float()[ids]
    y = situ_glu(*(a @ g.float().mT).chunk(2, -1), 4.0, 25.0) @ w.float().mT
    if v:
        y = (y * v[0].unsqueeze(-1)).flatten(0, 1)[inv].sum(1)
    return y.detach(), *torch.autograd.grad(y, args, dy)


def mx_experts(variant, capacity=128):
    c = DEFAULT_MOE_CONFIG
    q = c.prepared
    gate = replace(q.gate_up, glu_quant_vec=4 if variant != 0 else 1)
    if variant == 2:
        gate = replace(gate, tile_n=64)
    c = replace(
        c,
        training_state="gate_up_bf16",
        save_expert_output=True,
        fuse_saved_route=True,
        combine_reduce_engine="token",
        dx_reduce_engine="token",
        prepared=replace(q, input_preparation="quantize_once", gate_up=gate),
    )
    return experts(c) if capacity % 128 == 0 else c


def candidate(
    kind, arm, plan, idx, ids, inv, *, fixed_weight_scale=False, rotation_size=128
):
    if kind == "dense":
        if arm == "mx":
            gate = ("128x64", "64x64", "128x128")[idx]
            return lambda *a: saved_situ(*a, gate_tile=gate), {"gate_tile": gate}
        p = SiTUSchedule(**plan)
        p = (
            p,
            replace(p, gate_path="pingpong" if p.gate_path == "tma" else "tma"),
            replace(p, down_k128=not p.down_k128),
        )[idx]
        return lambda *a: situ_eden(
            *a, schedule=p, rotation_size=rotation_size
        ), asdict(p)
    if arm == "mx":
        c = mx_experts(idx, ids.shape[1])
        return lambda x, g, w, v: saved_situ_experts(
            x, g, w, (ids, v, inv), config=c
        ), c.to_dict()
    h128 = plan.get("expert_width", 128) == 128
    p = SiTUExpertSchedule(**{k: v for k, v in plan.items() if k != "expert_width"})
    p = (
        p,
        replace(p, gate="pingpong" if p.gate == "tma" else "tma"),
        replace(
            p,
            adjoint="wide_route"
            if p.adjoint == "paired"
            else ("paired" if h128 else "strips_wide"),
        ),
    )[idx]
    return lambda x, g, w, v: situ_eden_routed_experts(
        x,
        g,
        w,
        (ids, v, inv),
        schedule=p,
        route_gradient="hidden",
        rotation_size=16,
        square_weights=h128,
        fixed_weight_scale=fixed_weight_scale,
    ), asdict(p)


def screen(graph, reference):
    f, b, y, grads = graph
    f.replay()
    b.replay()
    scores = []
    for a, r in zip((y, *grads), reference, strict=True):
        a, r = a.float().flatten(), r.float().flatten()
        scores.append(
            (
                torch.nn.functional.cosine_similarity(a, r, dim=0).item(),
                ((a - r).norm() / r.norm()).item(),
            )
        )
    if not all(c > 0.85 and err < 0.6 for c, err in scores):
        raise ValueError(scores)
    durations = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for _ in range(7):
        row = []
        for _ in range(8):
            events[0].record()
            f.replay()
            events[1].record()
            b.replay()
            events[2].record()
            events[2].synchronize()
            row.append(
                [
                    events[0].elapsed_time(events[1]),
                    events[1].elapsed_time(events[2]),
                    events[0].elapsed_time(events[2]),
                ]
            )
        durations.append([sum(col) / len(row) for col in zip(*row, strict=True)])
    return [median(col) for col in zip(*durations[2:], strict=True)], scores


def speed(groups):
    ratios = []
    for group in groups:
        ratios.append(
            [
                median(r[i] for r in group if r[0] == "mx")
                / median(r[i] for r in group if r[0] == "nv")
                for i in (1, 2, 3)
            ]
        )
    return ratios, [1 / median(1 / r for r in col) for col in zip(*ratios, strict=True)]


def compare(kind, shape, plan):
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    winners = {}
    trials = {"mx": [], "nv": []}
    for idx in range(3):
        for arm in ("mx", "nv") if idx % 2 == 0 else ("nv", "mx"):
            fn, cfg = candidate(kind, arm, plan, idx, ids, inv)
            t = time.monotonic()
            graph = capture(fn, args, dy)
            ms, scores = screen(graph, ref)
            trials[arm].append(
                {
                    "config": cfg,
                    "ms": ms,
                    "cosine_rel_l2": scores,
                    "setup_s": time.monotonic() - t,
                }
            )
            print(shape, arm, idx, ms, flush=True)
            if arm not in winners or ms[-1] < trials[arm][winners[arm][0]]["ms"][-1]:
                winners[arm] = (idx, graph)
    pair = measure({arm: g for arm, (_, g) in winners.items()}, ("mx", "nv"), 12)
    groups, ratio = speed(pair["groups"])
    print("ratio", shape, ratio, flush=True)
    return dict(
        shape=shape,
        trials=trials,
        selected={arm: i for arm, (i, _) in winners.items()},
        ratios=groups,
        speedup=ratio,
        **pair,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("dense", "moe"))
    p.add_argument("output", type=Path)
    p.add_argument("--indices", type=int, nargs="+")
    args = p.parse_args()
    shapes = cases(args.kind)
    prop = torch.cuda.get_device_properties(0)
    report = {
        "kind": args.kind,
        "device": prop.name,
        "sm_count": prop.multi_processor_count,
        "torch": torch.__version__,
        "orders": ORDERS,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices or range(len(shapes)):
            torch.compiler.reset()
            report["rows"].append(compare(args.kind, *shapes[i]))
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
