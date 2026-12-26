"""Check E36 tuning, persistent cache isolation and fullgraph winner execution."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.autotune.situ_experts import tune_situ_experts
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts

from .compare_situ_mx import capture, inputs
from .eden_banks import schedule


def evaluate(cache, *, reload):
    shape = (36, 1280, 6, 768, 128)
    path = cache / "observations.jsonl"
    if path.exists() != reload:
        raise ValueError(
            "Use a new cache for cold selection, and the same cache for reload"
        )
    results = {}
    for key in ("dynamic", "constant") if reload else ("constant", "dynamic"):
        results[key] = qualify(cache, shape, key, reload)
    if results["constant"]["context"] == results["dynamic"]["context"]:
        raise ValueError("Aliased numerical policies")
    trials = [json.loads(line) for line in path.read_text().splitlines()]
    return {
        "results": results,
        "shape": shape,
        "trials": [
            {
                "context": t["context_id"],
                "status": t["outcome"]["status"],
                "median_ms": t["outcome"]["median_ms"],
                "error": t["outcome"].get("error"),
                "plan": t["config"],
            }
            for t in trials
        ],
    }


def qualify(cache, shape, key, reload):
    args, ids, inv, dy = inputs(shape)
    fixed = key == "constant"
    opts = {
        "route_gradient": "hidden",
        "rotation_size": 16,
        "square_weights": True,
        "fixed_weight_scale": fixed,
    }
    state = torch.cuda.get_rng_state()

    def select():
        return tune_situ_experts(
            *args[:3], (ids, args[3], inv), output_dir=cache, max_trials=8, **opts
        )

    first = select()
    second = select()
    if (
        (first.session_id == "cache") != reload
        or second.session_id != "cache"
        or second.evaluated_trials != 0
    ):
        raise ValueError("Wrong cache state")
    if first.config != second.config or not torch.equal(
        state, torch.cuda.get_rng_state()
    ):
        raise ValueError("Selection changed config or consumed RNG")
    plan = first.config
    plan.plan(rotation_size=16, square_weights=True, fixed_weight_scale=fixed)

    def compiled(cfg):
        def layer(x, g, w, v):
            return situ_eden_routed_experts(
                x, g, w, (ids, v, inv), schedule=cfg, **opts
            )

        torch.compiler.reset()
        return capture(layer, args, dy)

    baseline = compiled(replace(SiTUExpertSchedule(**schedule()), overlap_scan=""))
    actual = compiled(plan)
    relative = []
    for seed in (918, 919):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        tensors = []
        states = []
        for f, b, y, grads in (baseline, actual):
            torch.manual_seed(seed)
            f.replay()
            b.replay()
            tensors.append((y, *grads))
            states.append(torch.cuda.get_rng_state())
        if not torch.equal(*states):
            raise ValueError("RNG progression changed")
        row = []
        for i, (ref, got) in enumerate(zip(*tensors, strict=True)):
            error = float(
                (ref.float() - got.float()).norm() / ref.float().norm().clamp_min(1e-20)
            )
            if not error <= 0.005 or (i in (0, 4) and not torch.equal(ref, got)):
                raise ValueError(("Winner replay mismatch", key, i, error))
            row.append(error)
        relative.append(row)
    result = {
        "context": first.context_id,
        "cold_trials": first.evaluated_trials,
        "elapsed_s": first.elapsed_s,
        "score_ms": first.median_ms,
        "plan": asdict(plan),
        "reload": reload,
        "warm_cache": True,
        "relative_l2": relative,
    }
    print(
        key,
        first.context_id,
        first.evaluated_trials,
        plan.overlap_scan,
        first.median_ms,
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh path")
    with torch.cuda.stream(torch.cuda.Stream()):
        result = evaluate(args.cache, reload=args.reload)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
