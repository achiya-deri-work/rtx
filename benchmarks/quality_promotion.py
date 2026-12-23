"""Independent first-hit deployment study. Each arm runs in a fresh interpreter."""

import argparse
import hashlib
import json
import os
import random
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from .acquisition_cohort import architecture, fold, geometries
from .quality_train import shape
from .search_learning import load, write

SEED = 83471
ARMS = ("current", "quality", "deep")


def panel(specs, rules):
    rng = random.Random(SEED)
    keys = {architecture(s) for s in specs}
    seen = {shape(f, w) for s in specs for f, w in geometries(s).items()}
    seen.update(shape(r["family"], w) for r in rules for w in r["positive"])
    cases = []
    for i in range(12):
        sparse = i % 4 in (1, 2)
        for _ in range(10000):
            width = rng.choice([512, 768, 1024, 1536, 2048])
            if i in (0, 7):
                width = rng.choice([1536, 2048])
            heads = width // rng.choice([64, 128])
            kv = rng.choice(
                [h for h in (heads, heads // 2, heads // 4) if h and heads % h == 0]
            )
            tokens = rng.choice(
                [3072, 4608, 6144, 7680, 9216, 10752, 12288, 13824, 15360, 16896, 18432]
            )
            experts = rng.choice([24, 32, 48, 60, 64, 96]) if sparse else 0
            if i in (1, 6):
                experts = 32
            top = rng.choice([2, 4, 6, 8]) if sparse else 0
            hidden = (
                rng.choice([128, 256, 384])
                if sparse
                else rng.randrange(2 * width, 4 * width + 1, 128)
            )
            if sparse and (
                tokens * top % (32 * experts)
                or tokens * top < 128 * experts
                or tokens * top > 65536
                or width * experts * hidden > 48 * 2**20
            ):
                continue
            spec = {
                "width": width,
                "depth": 12,
                "heads": heads,
                "kv": kv,
                "lengths": [512] * (tokens // 512),
                "hidden": hidden,
                "experts": experts,
                "top_k": top,
                "shared": 0,
                "causal": False,
                "recipe": "saved" if i in (3, 4, 11) else "ordinary",
            }
            shapes = {shape(f, w) for f, w in geometries(spec).items()}
            if (
                heads not in (4, 8, 12, 16, 24, 32)
                or architecture(spec) in keys
                or shapes & seen
                or fold(spec) != "test"
            ):
                continue
            keys.add(architecture(spec))
            seen.update(shapes)
            order = list(ARMS)
            if (i // 4 + i % 2 + sparse) % 2:
                order[:2] = reversed(order[:2])
            cases.append({"index": i, "board": i % 2, "spec": spec, "order": order})
            break
        else:
            raise ValueError("unable to reserve disjoint architecture " + str(i))
    return cases


def prepare(root, history, sources):
    from .quality_train import cohort

    specs = [s["spec"] for s in load(history)]
    specs.extend(s["spec"] for source in sources for s in cohort(source))
    specs.extend(
        m["spec"] for m in json.loads((root / "plan.json").read_text())["models"]
    )
    study = panel(specs, json.loads((root / "rules.json").read_text()))
    with (root / "panel.json").open("x") as f:
        json.dump(study, f, indent=2)


def environment():
    from .tuning_regression import metadata

    env = metadata()
    env["board_hash"] = hashlib.sha256(env.pop("uuid").encode()).hexdigest()
    return env


def fixture(case, cache, level, *, arm=None):
    import torch

    from .model_autotune import Block, Model, effort

    spec = Model(**case["spec"])
    torch.manual_seed(SEED + case["index"])
    if case.get("stock_policy"):
        from rtx import AutotunePolicy

        policy = AutotunePolicy.preset(level)
    else:
        policy = replace(effort(level), seed=SEED)
    if case.get("hierarchical") and (
        arm == "quality" or case.get("full_depth_control")
    ):
        policy = replace(policy, hierarchical_search=True)
    layer = Block(
        spec,
        mode="balanced",
        cache=cache,
        policy=policy,
        backend="mxfp8",
        device="cuda",
    ).ffn
    x = torch.randn(
        (spec.tokens, spec.width),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    dy = torch.randn_like(x)
    return layer, x, dy


def cold(root, case, arm, out, *, integrated=False, mobile=False):
    import torch

    from rtx.autotune import compile_ahead, mlp, moe, routing

    from .quality_search import install
    from .tuning_regression import observe

    env = environment()
    level = "thorough" if arm == "deep" else case.get("effort", "balanced")
    cache = out / "cache"
    layer, x, dy = fixture(case, cache, level, arm=arm)
    logs = []

    def wrapper(make):
        def create(*args, **kwargs):
            tuner = make(*args, **kwargs)
            a = tuner.adapter
            rec = {"family": a.context.family, "workload": a.context.workload}
            if not integrated and arm != "current":
                rec["plan"] = install(tuner, root)
            logs.append(rec)
            return tuner

        return create

    before = observe()
    torch.cuda.synchronize()
    started = time.monotonic()
    from rtx.autotune import _opening

    apply = _opening.apply

    def record(tuner, policy):
        report = apply(tuner, policy)
        logs[-1]["plan"] = report
        return report

    with ExitStack() as stack:
        if case.get("full_depth_control") and arm == "current":
            from rtx.autotune import _hierarchy

            stack.enter_context(patch.object(_hierarchy, "plateau", return_value=False))
        if not integrated or (arm == "current" and not case.get("hierarchical")):
            stack.enter_context(
                patch.object(_opening, "device_supported", return_value=False)
            )
        elif mobile:
            stack.enter_context(
                patch.object(_opening, "device_supported", return_value=True)
            )
        if integrated:
            stack.enter_context(patch.object(_opening, "apply", record))
        for mod, key in (
            (mlp, "make_mlp_tuner"),
            (moe, "make_moe_tuner"),
            (routing, "make_flat_effort_autotuner"),
        ):
            stack.enter_context(patch.object(mod, key, wrapper(getattr(mod, key))))
        pool = stack.enter_context(
            compile_ahead(workers="auto", depth=5, speculate=True)
        )
        y = layer(x)
        grads = torch.autograd.grad(y, (x, *layer.parameters()), dy)
        torch.cuda.synchronize()
        returned = time.monotonic() - started
    wall = time.monotonic() - started
    if not torch.stack([v.isfinite().all() for v in (y, *grads)]).all().item():
        raise ValueError("nonfinite output or gradient")
    records = []
    for path in sorted((cache / "runtime_winners").glob("*/*/*.json")):
        d = json.loads(path.read_text())
        ev = d["metadata"].get("tuning_evidence", {})
        records.append(
            {
                "family": d["family"],
                "config_id": d["config_id"],
                "ms": d["median_ms"],
                "trials": ev.get("attempted_trials"),
                "reason": (ev.get("winner_decision") or {}).get("reason"),
                "fallback": ev.get("timing_fallback", False),
            }
        )
    report = {
        "env": env,
        "case": case,
        "arm": arm,
        "level": level,
        "wall": wall,
        "returned": returned,
        "searches": logs,
        "winners": records,
        "before": before,
        "after": observe(),
        "errors": pool.errors,
        "workers": pool.worker_count,
    }
    write(out / "result.json", report)
    print(
        case["index"],
        arm,
        round(wall, 2),
        [l["family"] for l in logs],
        records,
        pool.errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("arm", choices=(*ARMS, "replay"))
    parser.add_argument("--integrated", action="store_true")
    parser.add_argument(
        "--mobile",
        action="store_true",
        help="Probe unqualified hardware in this process only",
    )
    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=0,
        help="Target GPU warmup before each replay block",
    )
    args = parser.parse_args()
    if args.warmup_ms < 0 or (args.warmup_ms and args.arm != "replay"):
        parser.error("--warmup-ms requires replay and a nonnegative duration")
    root = args.root.resolve()
    case = json.loads((root / "panel.json").read_text())[args.index]
    if case["index"] != args.index:
        raise ValueError("panel mismatch")
    out = root / f"{args.index}-{args.arm}"
    out.mkdir(exist_ok=False)
    for var in (
        "RTX_CUTE_OBJECT_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
    ):
        os.environ[var] = str(out / var)
    from .tuning_regression import observe

    observe()
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.arm == "replay":
            from .quality_deployment import replay

            replay(
                root,
                case,
                out,
                arms=ARMS[:2] if args.integrated else ARMS,
                warmup_ms=args.warmup_ms,
            )
        else:
            cold(
                root,
                case,
                args.arm,
                out,
                integrated=args.integrated,
                mobile=args.mobile,
            )


if __name__ == "__main__":
    main()
