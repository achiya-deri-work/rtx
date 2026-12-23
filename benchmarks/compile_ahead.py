"""Cold CPU export scaling or matched GPU search replay from interaction cases.

Replay is an independent measurement on the current source. Never writes to
the discovery campaign, its winner database or the mutation verification queue.
"""

import argparse
import json
import os
import tempfile
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace


def cpu(cases, args):
    from rtx.autotune.compile_ahead import _Pool
    from rtx.autotune.moe import MXFP8MoEConfig
    from rtx.kernels import _expert_cache
    from rtx.runtime import load_kernel_symbol

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not args.workers:
        raise ValueError(
            "CPU export needs CUDA_VISIBLE_DEVICES='' and positive workers"
        )
    # This namespace is for CPU throughput measurement only, never GPU loading.
    _expert_cache._export_device = (12, 0, "cpu-only", args.sms)
    load_kernel_symbol("routing_sinkhorn", "compile_sinkhorn_stage")
    targets = [
        (SimpleNamespace(**c["context"]), MXFP8MoEConfig.from_dict(c["base"]))
        for c in cases
        if c["family"] == "mxfp8_balanced_experts"
    ]
    if not targets:
        raise ValueError("no expert cases")
    start = time.monotonic()
    pool = _Pool(args.workers, 1, _expert_cache._target())
    try:
        for ctx, cfg in targets:
            pool.prepare(ctx, cfg)
        ready = time.monotonic() - start
    finally:
        pool.close()
    return {
        "seconds": time.monotonic() - start,
        "ready": ready,
        "stats": pool.stats,
        "errors": pool.errors,
    }


def replay(cases, root, args):
    import torch

    from rtx.autotune import compile_ahead, mlp, moe, routing
    from rtx.autotune.store import InMemoryTuningStore
    from rtx.kernels import _expert_cache as cache

    from . import model_autotune as suite
    from . import reverse_ablation as replay_cases
    from .tuning_regression import metadata

    result = {"env": metadata(), "results": []}
    scope = (
        compile_ahead(workers=args.workers, depth=args.depth)
        if args.workers
        else nullcontext()
    )
    start = time.monotonic()
    with torch.cuda.stream(torch.cuda.Stream()), scope as pool:
        for case in cases:
            if args.search:
                case = {**case, "effort": args.search}
            t = time.monotonic()
            a = replay_cases.fixture(case, root / "fixture", args.seed)
            torch.cuda.synchronize()
            ready = time.monotonic()
            stats = cache._stats.copy()
            records = []
            if args.search:
                store = InMemoryTuningStore()
                policy = replace(suite.effort(args.search), seed=args.seed)
                make = {
                    replay_cases.MOE: moe.make_moe_tuner,
                    replay_cases.MLP: mlp.make_mlp_tuner,
                    replay_cases.ROUTE: routing.make_flat_effort_autotuner,
                }[case["family"]]
                winner = make(a, store, policy).tune()
                for row in store.records(a.context):
                    records.append(
                        {
                            "cid": row["config_id"],
                            "status": row["outcome"]["status"],
                            "ms": row["outcome"]["median_ms"],
                            "error": row["outcome"]["max_abs_error"],
                            "elapsed_s": row["elapsed_s"],
                            "wait": row["metadata"].get("compile_ahead_wait_s", 0),
                        }
                    )
                selected = a.config_id(winner.config)
                selected_config = winner.config
            else:
                _, configs = replay_cases.cube(a, case)
                items = list(configs.values())
                for i, c in enumerate(items):
                    if pool:
                        pool.prepare(a.context, c, items[i + 1 : i + args.depth])
                    outcome = a.evaluate(c)
                    if not outcome.successful:
                        raise RuntimeError(outcome.error or outcome.status)
                    records.append(
                        {
                            "cid": a.config_id(c),
                            "status": outcome.status,
                            "ms": outcome.median_ms,
                            "eligible": outcome.timing_eligible,
                            "error": outcome.max_abs_error,
                        }
                    )
                selected = min(
                    (r for r in records if r["eligible"]),
                    key=lambda r: r["ms"],
                    default={},
                ).get("cid")
                selected_config = configs.get(selected)
            torch.cuda.synchronize()
            info = {
                "model": case["model"],
                "family": case["family"],
                "setup_s": ready - t,
                "search_s": time.monotonic() - ready,
                "owner": cache._stats - stats,
                "records": records,
                "selected": selected,
                "selected_config": a.serialize(selected_config)
                if selected_config is not None
                else None,
            }
            print(json.dumps(info), flush=True)
            result["results"].append(info)
            del a
    result.update(
        seconds=time.monotonic() - start,
        stats=pool.stats if pool else {},
        errors=pool.errors if pool else [],
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--sms", type=int, default=170)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--seed", type=int, default=19381)
    p.add_argument("--search", choices=["quick", "balanced", "thorough", "extensive"])
    p.add_argument("--uncached", action="store_true")
    args = p.parse_args()
    if (
        not 0 <= args.workers <= 16
        or not 1 <= args.depth <= 8
        or (args.workers and args.uncached)
        or (not args.cpu and not args.indices)
        or args.output.exists()
    ):
        p.error("check workers, depth, output path and GPU case indices")
    cases = json.loads(args.cases.read_text())
    if args.indices:
        cases = [cases[i] for i in args.indices]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ.pop("RTX_EXPERT_CUTE_CACHE_DIR", None)
        os.environ.pop("RTX_CUTE_OBJECT_CACHE_DIR", None)
        if not args.uncached:
            os.environ["RTX_CUTE_OBJECT_CACHE_DIR"] = str(root / "objects")
        result = cpu(cases, args) if args.cpu else replay(cases, root, args)
    result["args"] = vars(args)
    with args.output.open("x") as out:
        json.dump(result, out, default=str, indent=2, allow_nan=False)
    print(result["seconds"], result["stats"], result["errors"])


if __name__ == "__main__":
    main()
