"""Matched fullgraph dense MXFP8 SwiGLU training, including the two save formats."""

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_mxfp8_glu import SavedSwiGLUSchedule, saved_swiglu
from rtx.mlp import MXFP8MLPConfig, mxfp8_mlp
from rtx.runtime import clear_runtime_caches

from .compare_situ_backward import ORDERS, capture

ARMS = ("recompute", "mxfp8", "gu_bf16", "gu_mxfp8")


def schedule(root, spec, name, args):
    from rtx._mlp_schedules import training_default
    from rtx.autotune.mlp import tune_mxfp8_mlp
    from rtx.autotune.saved_swiglu import tune_saved_swiglu

    f = root / f"{spec}-{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    if name.startswith("gu_"):
        result = tune_saved_swiglu(*args, state=name[3:], output_dir=root / "tunenew")
        config = asdict(result.config)
    else:
        m, k, h = map(int, spec.split(","))
        result = tune_mxfp8_mlp(
            *args,
            backward_state=name,
            max_trials=8,
            time_budget_s=60,
            qualification_incumbent=training_default(m, k, h, k, name == "mxfp8"),
            output_dir=root / "tune",
            search="balanced",
        )
        config = result.config.to_dict()
    f.write_text(json.dumps(config))
    return config


def function(name, config):
    if name.startswith("gu_"):
        plan = SavedSwiGLUSchedule(**config)
        return lambda *args: saved_swiglu(*args, state=name[3:], schedule=plan)
    plan = MXFP8MLPConfig.from_dict(config)
    return lambda *args: mxfp8_mlp(*args, config=plan, backward_state=name)


def allocation(fn, args, dy):
    # Measure each arm before creating the timing graphs. Include all
    # long-lived runner buffers first allocated during warmup.
    torch.compiler.reset()
    clear_runtime_caches(preserve_compiled=True)
    gc.collect()
    base = torch.cuda.memory_allocated()
    run = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        torch.autograd.grad(run(*args), args, dy)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    y = run(*args)
    fwd = torch.cuda.memory_allocated() - base
    grads = torch.autograd.grad(y, args, dy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert all(torch.isfinite(t).all() for t in (y, *grads))
    return {"resident": resident, "after_forward": fwd, "peak": peak}


def sample(graphs):
    f, b = graphs[:2]
    events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(8)
    ]
    for t, u, v in events:
        t.record()
        f.replay()
        u.record()
        b.replay()
        v.record()
    events[-1][-1].synchronize()
    return [
        sum(e[i].elapsed_time(e[j]) for e in events) * 1000 / len(events)
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]


def compare(root, spec):
    m, k, h = map(int, spec.split(","))
    torch.manual_seed(713)

    def rand(r, c, s):
        return (torch.randn(r, c, device="cuda") * s).bfloat16().requires_grad_()

    args = rand(m, k, 1), rand(2 * h, k, 0.02), rand(k, h, 0.02)
    dy = rand(m, k, 0.01).detach()
    plans = {n: schedule(root, spec, n, args) for n in ARMS}
    functions = {n: function(n, p) for n, p in plans.items()}
    # Measure the other BF16 backward path with the same forward tile.
    plan = plans["gu_bf16"]
    other = "128x128" if plan["tile"] == "separate" else "separate"
    functions["alternate"] = function("gu_bf16", dict(plan, tile=other))
    memory = {n: allocation(f, args, dy) for n, f in functions.items()}
    torch.compiler.reset()
    clear_runtime_caches(preserve_compiled=True)
    graphs = {}
    errors = {}
    for n, fn in functions.items():
        torch.compiler.reset()
        f, b, y, g = graphs[n] = capture(fn, args, dy)
        f.replay()
        b.replay()
        if n == "recompute":
            ref = [t.detach().clone() for t in (y, *g)]
        assert all(torch.isfinite(t).all() for t in (y, *g))
        errors[n] = [
            float(
                (t.detach().float() - r.float()).norm()
                / r.float().norm().clamp_min(1e-20)
            )
            for t, r in zip((y, *g), ref, strict=True)
        ]
        if n == "alternate":
            u = graphs["gu_bf16"]
            assert all(
                torch.equal(a, b) for a, b in zip((y, *g), (u[2], *u[3]), strict=True)
            )
    # Compare directly to both incumbents. Rotate pair order each group.
    results = {}
    pairs = (
        [("recompute", n) for n in ARMS[1:]]
        + [("mxfp8", n) for n in ARMS[2:]]
        + [("gu_bf16", "alternate")]
    )
    for n in functions:
        for _ in range(3):
            sample(graphs[n])
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        for base, n in pairs[i:] + pairs[:i]:
            group = [sample(graphs[base if a == "A" else n]) for a in order]
            results.setdefault(f"{base}_vs_{n}", []).append(group)
    summary = {}
    for name, groups in results.items():

        def stats(arm, groups=groups):
            return [
                median(
                    s[j]
                    for group, order in zip(groups, ORDERS, strict=True)
                    for s, a in zip(group, order, strict=True)
                    if a == arm
                )
                for j in range(3)
            ]

        summary[name] = {"control": stats("A"), "candidate": stats("B")}
    print("RESULT", spec, summary, errors, memory, flush=True)
    return {
        "shape": [m, k, h],
        "plans": plans,
        "memory_bytes": memory,
        "relative_l2": errors,
        "median_us": summary,
        "groups_us": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--plans",
        type=Path,
        required=True,
        help="Use a dedicated schedule directory per device and software version",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["4096,512,1280", "8192,1024,2560", "4096,2048,3072"],
    )
    opts = parser.parse_args()
    opts.plans.mkdir(parents=True, exist_ok=True)
    result = {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "orders": ORDERS,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in opts.shapes:
            print("START", shape, flush=True)
            result["rows"].append(compare(opts.plans, shape))
            opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
