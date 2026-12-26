"""A/B routed SiTU forward with identical packed weights, graph and routes."""

import argparse
import json
from pathlib import Path

import torch

from rtx._frozen_situ import ForwardPlan, FrozenNV

from .compare_situ_experts import H128_TRAINING, sample
from .compare_situ_inference import capture, measure


@torch.inference_mode()
def compare(idx):
    shape = H128_TRAINING[idx]
    e, c, k, _, _ = shape
    (x, g, w, v), ids, inv, _ = sample(*shape)
    panel = {1: 384, 2: 256, 3: 384}.get(idx, 0)
    mod = FrozenNV(g, w, panel=panel)

    def fn(x, ids, v, inv, plan):
        return mod(x, ids, v, inv, plan)

    graphs, results = {}, {}
    plans = {
        key: ForwardPlan(scatter=True, panel=panel, grouped_scales=key == "B")
        for key in "AB"
    }
    for key, plan in plans.items():
        graphs[key], results[key] = capture(fn, (x, ids, v, inv, plan))
    # Match compiled peak divisions with compiled divisions, eager with eager.
    ref = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    drift = []
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        x.normal_()
        ids.copy_(
            torch.stack(
                [torch.randperm(len(x), device=x.device) for _ in range(k)]
            ).view(e, c)
        )
        inv.copy_(
            (
                ids.view(k, -1).argsort(1)
                + torch.arange(k, device=x.device)[:, None] * len(x)
            ).T
        )
        for graph in graphs.values():
            graph.replay()
        expected = ref(x, ids, v, inv, plans["A"])
        eager = fn(x, ids, v, inv, plans["A"])
        assert torch.equal(fn(x, ids, v, inv, plans["B"]), eager)
        drift.append(float((eager.float() - expected).norm() / expected.float().norm()))
        for y in results.values():
            assert torch.equal(y, expected) and torch.isfinite(y).all()
    times = measure(graphs, 16)
    print(idx, shape, times["ms"], times["speedup"], flush=True)
    return {"shape": shape, "panel": panel, "eager_compiled_l2": drift, **times}


def training(idx, against_mx):
    from dataclasses import asdict, replace

    from .compare_situ_joined import replay
    from .compare_situ_mx import capture as capture_train
    from .compare_situ_mx import measure as measure_train
    from .compare_situ_mx import oracle, screen, speed
    from .compare_situ_step import dynamic, schedules

    shape, plans = schedules(idx, wide=True)
    args, ids, inv, dy = sample(*shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    checks = {}
    for key in ("original", "grouped", "mx") if against_mx else ("original", "grouped"):
        arm = "mx" if key == "mx" else "nv"
        plan = (
            replace(plans[arm], grouped_scales=True) if key == "grouped" else plans[arm]
        )

        def fn(x, g, w, v, arm=arm, plan=plan):
            return dynamic(arm, plan, x, g, w, (ids, v, inv))

        graphs[key] = capture_train(fn, args, dy)
        checks[key] = screen(graphs[key], ref)[1]

    for seed in (711, 712, 713):
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
        for key in ("original", "grouped"):
            torch.manual_seed(seed)
            replay(graphs[key])
            if key == "original":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
        a, b = graphs["original"], graphs["grouped"]
        for u, v in zip((a[2], *a[3]), (b[2], *b[3]), strict=True):
            assert torch.equal(u, v) and u.isfinite().all()
    reference = "mx" if against_mx else "original"
    times = measure_train(
        {"mx": graphs[reference], "nv": graphs["grouped"]}, ("mx", "nv"), 12
    )
    ratios, total = speed(times["groups"])
    print(idx, shape, reference, total, flush=True)
    # The common phase timer uses mx/nv internally. Label the actual control.
    times["ms"] = {reference: times["ms"]["mx"], "grouped": times["ms"]["nv"]}
    for group in times["groups"]:
        group[:] = [(reference if k == "mx" else "grouped", *t) for k, *t in group]
    return {
        "shape": shape,
        "config": asdict(replace(plans["nv"], grouped_scales=True)),
        "mx_config": plans["mx"].to_dict() if against_mx else None,
        "cosine_rel_l2": checks,
        "ratios": ratios,
        "speedup": total,
        **times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="+", type=int)
    p.add_argument("--mode", choices=["frozen", "train", "mx"], default="frozen")
    a = p.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "mode": a.mode,
        "A": "mx" if a.mode == "mx" else "original",
        "B": "grouped4",
        "replays": 16 if a.mode == "frozen" else 12,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.ids:
            torch.compiler.reset()
            report["rows"].append(
                compare(idx) if a.mode == "frozen" else training(idx, a.mode == "mx")
            )
            a.out.write_text(json.dumps(report, allow_nan=False) + "\n")
