"""H256 integration test with the public first-hit schedule and compiled training."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.autotune.situ_experts import tune_situ_experts
from rtx.experimental_mxfp8_glu import saved_situ_experts

from .compare_situ_mx import (
    candidate,
    capture,
    inputs,
    measure,
    mx_experts,
    oracle,
    screen,
    speed,
)


def mx_plans(c):
    for i in range(3):
        yield mx_experts(i, c)
    cfg = mx_experts(2, c)
    p = cfg.prepared
    for gate, down in (
        (replace(p.gate_up, raster="m"), p.down),
        (replace(p.gate_up, grid_swizzle=1), p.down),
        (replace(p.gate_up, grid_swizzle=4), p.down),
        (p.gate_up, replace(p.down, raster="m")),
        (replace(p.gate_up, raster="m", grid_swizzle=1), p.down),
    ):
        yield replace(cfg, prepared=replace(p, gate_up=gate, down=down))


def search_mx(args, ids, inv, dy, ref):
    trials = []
    best = None
    best_ms = float("inf")
    for i, cfg in enumerate(mx_plans(ids.shape[1])):

        def op(x, g, w, v, cfg=cfg):
            return saved_situ_experts(x, g, w, (ids, v, inv), config=cfg)

        torch.compiler.reset()
        graph = capture(op, args, dy)
        ms, err = screen(graph, ref)
        if i == 0:
            base = [t.clone() for t in [graph[2], *graph[3]]]
        else:
            for a, b in zip(base, [graph[2], *graph[3]], strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        trials.append({"ms": ms, "checks": err, "config": cfg.to_dict()})
        print("MX", i, ms, flush=True)
        if ms[2] < best_ms:
            best = graph, cfg.to_dict(), err
            best_ms = ms[2]
    return *best, trials


def search_observations(cache, session_id, config, expected):
    records = []
    for line in (cache / "observations.jsonl").read_text().splitlines():
        obs = json.loads(line)
        if obs["session_id"] == session_id:
            outcome = obs["outcome"]
            records.append(
                {
                    "config": obs["config"],
                    "median_ms": outcome["median_ms"],
                    "status": outcome["status"],
                }
            )
    if len(records) != expected or not any(
        t["config"] == config and t["status"] == "ok" for t in records
    ):
        raise ValueError("Incomplete NVFP4 screen")
    return records


def compare(row, cache, expanded):
    shape = row["shape"]
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    h = shape[-1]

    def tune():
        return tune_situ_experts(
            *args[:3],
            (ids, args[3], inv),
            rotation_size=16,
            route_gradient="hidden",
            output_dir=cache,
            max_trials=8,
        )

    state = torch.cuda.get_rng_state()
    result = tune()
    again = tune()
    if (
        not torch.equal(state, torch.cuda.get_rng_state())
        or again.config != result.config
        or again.session_id != "cache"
        or again.evaluated_trials
    ):
        raise ValueError("Cache or RNG changed")
    cfg = asdict(result.config)
    print("PLAN", shape, result.evaluated_trials, cfg, flush=True)
    old = row["trials"]["nv"][row["selected"]["nv"]]["config"]
    graphs = {}
    checks = {}
    mx_trials = []
    for name, config in (("original", old), ("nv", cfg), ("mx", None)):
        if name == "mx" and expanded:
            graphs[name], mx, checks[name], mx_trials = search_mx(
                args, ids, inv, dy, ref
            )
            continue
        if name == "mx":
            idx = row["selected"]["mx"]
            fn, mx = candidate("moe", "mx", {}, idx, ids, inv)
            if json.loads(json.dumps(mx)) != row["trials"]["mx"][idx]["config"]:
                raise ValueError("Changed MXFP8 schedule")
        else:
            fn, _ = candidate(
                "moe", "nv", dict(config, expert_width=h), 0, ids, inv, rotation_size=16
            )
        graphs[name] = capture(fn, args, dy)
        checks[name] = screen(graphs[name], ref)[1]
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip(args[:3], (1, 0.02, 0.02), strict=True):
                t.normal_(std=std)
            dy.normal_(std=0.01)
            ids.add_(1).remainder_(args[0].size(0))
            inv.copy_(inv.roll(1, 0))
        for name in ("original", "nv"):
            torch.manual_seed(seed)
            f, b, _, _ = graphs[name]
            f.replay()
            b.replay()
            if name == "original":
                end = torch.cuda.get_rng_state()
            elif not torch.equal(end, torch.cuda.get_rng_state()):
                raise ValueError("Different RNG advance")
        a, b = graphs["original"], graphs["nv"]
        for u, v in zip([a[2], *a[3]], [b[2], *b[3]], strict=True):
            if not torch.isfinite(u).all():
                raise ValueError("Nonfinite")
            torch.testing.assert_close(u, v, atol=0, rtol=0)
    pair = measure(graphs, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    print(shape, sp, flush=True)
    return {
        "shape": shape,
        "config": cfg,
        "mx_config": mx,
        "mx_trials": mx_trials,
        "nv_trials": search_observations(
            cache, result.session_id, cfg, result.evaluated_trials
        ),
        "trials": result.evaluated_trials,
        "cache_hit": again.session_id == "cache",
        "checks": checks,
        "ratios": ratios,
        "speedup": sp,
        **pair,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--expanded", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.cache.mkdir(parents=True, exist_ok=False)
    rows = json.loads(Path("docs/nvfp4_goal/h256.json").read_text())
    if isinstance(rows, dict):
        rows = rows["rows"]
    data = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            data["rows"].append(compare(rows[i], a.cache, a.expanded))
            a.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
