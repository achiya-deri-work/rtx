"""Targeted, resumable component searches. Only the train split is scheduled."""

import argparse
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from .index_interactions import fold
from .search_learning import EXPERT, MLP, ROUTE, write

DEVICES = ("5090-0", "5090-1", "5060-laptop", "5070-laptop")
FIELDS = ("width", "heads", "kv", "hidden", "experts", "top_k", "shared")


def architecture(s):
    return tuple(s[k] for k in FIELDS)


def geometries(s):
    m, k, h = sum(s["lengths"]), s["width"], s["hidden"]
    e = s["experts"]
    if not e:
        return {
            MLP: dict(
                m=m,
                k=k,
                h=h,
                o=k,
                activation="silu",
                silu_math="division",
                phase="train",
                precision="mxfp8",
                **(
                    {"backward_state": "mxfp8", "saved_recipe": 7}
                    if s["recipe"] == "saved"
                    else {}
                ),
            )
        }
    top = s["top_k"]
    shapes = {
        EXPERT: {
            "tokens": m,
            "d_model": k,
            "experts": e,
            "top_k": top,
            "hidden": h,
            "capacity": m * top // e,
            "phase": "train",
        },
        ROUTE: {
            "m": m,
            "n": e,
            "k": top,
            "sinkhorn_iterations": 5,
            "dual_iterations": 5,
            "repair_rounds": 64,
            "phase": "train",
        },
    }
    if s["shared"]:
        shapes.update(geometries({**s, "experts": 0, "hidden": s["shared"]}))
    return shapes


def plan(old):
    rng = random.Random(23122026)
    used = {architecture(s) for s in old}
    physical = {
        (f, json.dumps(w, sort_keys=True))
        for s in old
        for f, w in geometries(s).items()
    }
    models = []
    tasks = {k: [] for k in DEVICES}
    for board, count in zip((*DEVICES, "holdout"), (16, 16, 8, 8, 12), strict=True):
        mobile = "laptop" in board
        for i in range(count):
            moe = i % 2 == 1
            split = "test" if board == "holdout" else "train"
            for _ in range(5000):
                k = rng.choice(
                    [256, 512, 768, 1024] if mobile else [512, 768, 1024, 1536, 2048]
                )
                heads = k // rng.choice([64, 128])
                if heads not in (4, 8, 12, 16, 24, 32):
                    continue
                kv = rng.choice(
                    [n for n in (heads, heads // 2, heads // 4) if n and heads % n == 0]
                )
                m = rng.choice(
                    [1536, 3072, 4608, 6144]
                    if mobile
                    else [3072, 4608, 6144, 7680, 9216, 12288]
                )
                e = (
                    rng.choice(
                        [16, 24, 32, 48, 64] if mobile else [24, 32, 48, 64, 96, 128]
                    )
                    if moe
                    else 0
                )
                top = rng.choice([2, 4, 6, 8]) if moe else 0
                h = (
                    rng.choice([128, 256, 384])
                    if moe
                    else (
                        rng.choice([2 * k, 3 * k, 4 * k])
                        if i % 4 == 0
                        else rng.choice([2 * k + 128, 3 * k + 256])
                    )
                )
                shared = 128 if moe and i % 4 == 1 else 0
                if moe and (
                    m * top % e
                    or m * top // e < 128
                    or m * top // e % 32
                    or (mobile and (k * h * e > 12 * 2**20 or m * top > 24576))
                    or (not mobile and k * h * e > 48 * 2**20)
                    or (shared and (m < 3072 or k > 1024))
                ):
                    continue
                spec = {
                    "width": k,
                    "depth": rng.choice([8, 12, 16]),
                    "heads": heads,
                    "kv": kv,
                    "lengths": [512] * (m // 512),
                    "hidden": h,
                    "experts": e,
                    "top_k": top,
                    "shared": shared,
                    "causal": bool(i % 3),
                    "recipe": "ordinary" if moe or i % 4 == 0 else "saved",
                }
                if architecture(spec) in used or fold(spec) != split:
                    continue
                shapes = {
                    (f, json.dumps(w, sort_keys=True))
                    for f, w in geometries(spec).items()
                }
                if split == "test" and shapes & physical:
                    continue
                used.add(architecture(spec))
                physical.update(shapes)
                break
            else:
                raise ValueError("shape pool exhausted")
            n = len(models)
            models.append({"index": n, "spec": spec, "split": split, "owner": board})
            if split == "train":
                for family in geometries(spec):
                    arms = ["acquisition"]
                    if i < 2:
                        arms.append("current")
                        if DEVICES.index(board) % 2 == i % 2:
                            arms.reverse()
                    tasks[board].extend(
                        {
                            "index": n,
                            "family": family,
                            "arm": arm,
                            "deep": i % 8 in (6, 7),
                        }
                        for arm in arms
                    )
    # Cross-board controls use the smaller laptop plans and matched seeds.
    for owner in DEVICES[-2:]:
        selected = [m for m in models if m["owner"] == owner][:2]
        for board in DEVICES:
            if board == owner:
                continue
            for entry in selected:
                for family in geometries(entry["spec"]):
                    tasks[board].append(
                        {
                            "index": entry["index"],
                            "family": family,
                            "arm": "acquisition",
                            "deep": False,
                        }
                    )
    return {"models": models, "tasks": tasks}


def case_for(entry, family):
    from rtx.autotune import moe, routing
    from rtx.routing import RoutingKernelConfig

    s = entry["spec"]
    w = geometries(s)[family]
    if family == MLP:
        tags = {
            "measurement_mode": "outer_capture",
            "warmup": 3,
            "samples": 5,
            "calls_per_sample": 3,
        }
        if not s["experts"]:
            tags["dense_structural_proposals"] = 64
    elif family == ROUTE:
        tags = {
            "initial": RoutingKernelConfig().to_dict(),
            "workload": {
                "top_k": s["top_k"],
                "real_tokens": w["m"],
                "d_model": s["width"],
                "sinkhorn_iterations": 5,
                "dual_iterations": 5,
                "repair_rounds": 64,
                "router_dim": 64,
                "rms_epsilon": 1e-6,
            },
            "measurement": routing.MEASUREMENT_CONTRACT,
            "source": routing._source_revision(),
        }
    else:
        tags = {
            "initial": moe.DEFAULT_MOE_CONFIG.to_dict(),
            "measurement": moe.MEASUREMENT_CONTRACT,
            "source": moe.source_revision(),
            "skip_discarded_pool_generation": True,
            "batch_contract": {
                "layout": "regular",
                "segment_alignment": 32,
                "sequences": 1,
            },
        }
    return {
        "model": entry["index"],
        "spec": s,
        "context": {"workload": w, "tags": tags},
        "family": family,
    }


def task_name(t):
    return f"m{t['index']:03}-{t['family']}-{t['arm']}"


def dense_plan(base, *, followup=False):
    # Use only the previous training split. Repeat the two small architectures
    # on both mobile and desktop hardware for cross-board comparisons.
    selected = {
        "5090-0": (0, 2, 32, 1),
        "5090-1": (18, 16, 40, 17),
        "5060-laptop": (32, 34),
        "5070-laptop": (46, 40),
    }
    if followup:
        selected = {
            "5090-0": (2,),
            "5090-1": (16,),
            "5060-laptop": (32,),
            "5070-laptop": (46,),
        }
    tasks = {b: [] for b in DEVICES}
    for j, board in enumerate(DEVICES):
        for i, n in enumerate(selected[board]):
            model = base["models"][n]
            if (
                model["index"] != n
                or model["split"] != "train"
                or MLP not in geometries(model["spec"])
            ):
                raise ValueError("expected a training MLP")
            pair = ("acquisition", "current")
            if (i + j) % 2:
                pair = pair[::-1]
            for arm in pair:
                tasks[board].append(
                    {"index": n, "family": MLP, "arm": arm, "deep": True}
                )
    return {
        "models": base["models"],
        "tasks": tasks,
        "fixed_trials": 24,
        "seconds": 120.0,
    }


def replay_dense(root, board, t, entry):
    import torch

    from .search_holdout import check_trial_match, replay

    out = root / board
    runs = []
    for arm in ("current", "acquisition"):
        path = out / (task_name({**t, "arm": arm}) + ".json.gz")
        if not path.exists():
            return
        with gzip.open(path, "rt") as f:
            runs.append(json.load(f))
    for key in (
        "seed",
        "manifest_hash",
        "env",
        "model_hashes",
        "seconds",
        "spec",
        "board",
        "family",
    ):
        if runs[0][key] != runs[1][key]:
            raise ValueError("unmatched " + key)
    try:
        check_trial_match(runs)
    except ValueError:
        print("incomplete pair", t["index"])
        return
    picks = [
        next(
            (
                row
                for row in r["records"]
                if row["cid"] == r["promoted"] and row["eligible"]
            ),
            None,
        )
        for r in runs
    ]
    with tempfile.TemporaryDirectory(dir=out) as td:
        path = Path(td)
        with torch.cuda.stream(torch.cuda.Stream()):
            replay(case_for(entry, MLP), picks, runs[0]["seed"], path)
        (path / "result.json").replace(out / f"m{t['index']:03}.replay.json")


def single(root, board, index, plan):
    import torch

    from .search_holdout import search

    t = plan["tasks"][board][index]
    entry = plan["models"][t["index"]]
    if entry["split"] != "train" or fold(entry["spec"]) != "train":
        raise ValueError("reserved architecture")
    args = SimpleNamespace(
        seconds=plan.get("seconds", 100.0 if t["deep"] else 60.0),
        arm=t["arm"],
        transfer=True,
        fixed_trials=plan.get("fixed_trials"),
        trace=True,
        route_guard=False,
        workers=4 if "laptop" in board else 6,
        trial_cap=plan.get("fixed_trials", 32 if t["deep"] else 16),
    )
    out = root / board
    key = task_name(t)
    with tempfile.TemporaryDirectory(dir=out, prefix=key + "-") as td:
        path = Path(td)
        for k in (
            "RTX_CUTE_OBJECT_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "CUDA_CACHE_PATH",
        ):
            os.environ[k] = str(path / k)
        with torch.cuda.stream(torch.cuda.Stream()):
            case = case_for(entry, t["family"])
            search(case, args, root, path)
        result = json.loads((path / "result.json").read_text())
        result.update(
            spec=entry["spec"],
            board=board,
            split=entry["split"],
            trial_cap=args.trial_cap,
            task=t,
            manifest_hash=hashlib.sha256((root / "plan.json").read_bytes()).hexdigest(),
        )
        if (
            result["strategy_errors"]
            or result["errors"]
            or len(result["records"]) != len(result["prepares"])
        ):
            raise RuntimeError(
                f"bad telemetry {result['strategy_errors'][:1]} {result['errors'][:1]}"
            )
        if not result["records"]:
            raise RuntimeError("empty session")
        tmp = path / "record.gz"
        with gzip.open(tmp, "wt") as fp:
            json.dump(result, fp, allow_nan=False)
        tmp.replace(out / (key + ".json.gz"))


def wait_for_idle(root, out):
    while True:
        if (root / "STOP").exists() or (out / "STOP").exists():
            return False
        jobs = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if not jobs:
            return True
        time.sleep(15)


def queue(root, board, plan):
    import fcntl

    out = root / board
    out.mkdir(exist_ok=True)
    lock = (out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failures = 0
    for i, t in enumerate(plan["tasks"][board]):
        key = task_name(t)
        if (out / (key + ".json.gz")).exists():
            continue
        if not wait_for_idle(root, out):
            return
        print(time.ctime(), i, key, flush=True)
        with (out / (key + ".log")).open("a") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.acquisition_cohort",
                    "single",
                    str(root),
                    board,
                    str(i),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            tail = (out / (key + ".log")).read_text(errors="replace")[-2500:]
            print("failed", key, tail[-300:], flush=True)
            failures += 1
            if (
                failures >= 2
                or result.returncode < 0
                or "illegal memory" in tail
                or "device-side assert" in tail
            ):
                raise RuntimeError("queue paused after worker failure")
        else:
            failures = 0
    if plan.get("fixed_trials"):
        for i, t in enumerate(plan["tasks"][board]):
            if (
                t["arm"] != "acquisition"
                or (out / f"m{t['index']:03}.replay.json").exists()
            ):
                continue
            if (root / "STOP").exists() or (out / "STOP").exists():
                return
            if not wait_for_idle(root, out):
                return
            print(time.ctime(), "replay", t["index"], flush=True)
            with (out / (task_name(t) + ".log")).open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.acquisition_cohort",
                        "replay",
                        str(root),
                        board,
                        str(i),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    print("complete", time.ctime())


def preflight(manifest):
    from rtx.autotune import moe, routing

    from . import model_autotune as suite

    for item in manifest["models"]:
        spec = suite.Model(**item["spec"])
        suite.Block(
            spec,
            mode="off",
            cache=Path("."),
            backend="mxfp8",
            policy=suite.effort("balanced"),
            device="meta",
        )
        if spec.experts:
            shape = (
                spec.tokens,
                spec.width,
                spec.experts,
                spec.tokens * spec.top_k // spec.experts,
                spec.top_k,
                spec.hidden,
            )
            moe.legal_tuning_initial(shape, moe.DEFAULT_MOE_CONFIG, "train")
            routing.make_routing_adapter(spec.tokens, spec.experts, spec.top_k, None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["prepare", "queue", "single", "replay", "status"]
    )
    p.add_argument("root", type=Path)
    p.add_argument("--dense-from", type=Path)
    p.add_argument(
        "--followup",
        action="store_true",
        help="Use the four-pair dense follow-up subset",
    )
    p.add_argument("board", nargs="?", choices=DEVICES)
    p.add_argument("index", nargs="?", type=int)
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        from .interaction_cohort import models

        manifest = (
            dense_plan(json.loads(args.dense_from.read_text()), followup=args.followup)
            if args.dense_from
            else plan([asdict(s) for s in models()])
        )
        if (root / "plan.json").exists():
            raise FileExistsError("existing cohort")
        preflight(manifest)
        write(root / "plan.json", manifest)
    manifest = json.loads((root / "plan.json").read_text())
    if args.command == "single":
        single(root, args.board, args.index, manifest)
    elif args.command == "replay":
        t = manifest["tasks"][args.board][args.index]
        replay_dense(root, args.board, t, manifest["models"][t["index"]])
    elif args.command == "queue":
        queue(root, args.board, manifest)
    else:
        for board, tasks in manifest["tasks"].items():
            print(
                board,
                len(list((root / board).glob("*.json.gz"))),
                "/",
                len(tasks),
                Counter(t["family"] for t in tasks),
            )


if __name__ == "__main__":
    main()
