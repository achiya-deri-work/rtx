"""Compare matched 303M SwiGLU baselines and NVFP4 activation trials across seeds."""

import argparse
import gzip
import json
import statistics
import time
from pathlib import Path

from benchmarks.sparse_mlm_report import atomic, offline, read, render, sample_gpu

ARMS = ("bf16", "mxfp8", "swiglu", "situ")
FORMATS = {"bf16": "bf16", "mxfp8": "mxfp8", "swiglu": "nvfp4", "situ": "nvfp4"}


def check_recipe(arm, cfg):
    precision = FORMATS[arm]
    if (
        cfg["arm"] != arm
        or cfg["forward"] != precision
        or cfg["backward"] != ("bf16" if precision == "bf16" else "mxfp8")
        or cfg["gate_scale"] != ("amax" if precision == "nvfp4" else None)
    ):
        raise ValueError(f"Incorrect precision policy for {arm}")
    # The initial two NVFP4 arms predate the additional baseline branches.
    return {
        k: v
        for k, v in cfg.items()
        if k not in ("arm", "forward", "backward", "gate_scale", "source", "device")
    }


def check_pair(data):
    items = list(data.items())
    if not items:
        return
    arm, (cfg, _) = items[0]
    expected = check_recipe(arm, cfg)
    streams = {}
    for arm, (cfg, rows) in items:
        if expected != check_recipe(arm, cfg):
            raise ValueError(f"Recipe, initial state, or dataset mismatch for {arm}")
        for i, r in rows.items():
            if "val/bits" in r and streams.setdefault(i, r["stream"]) != r["stream"]:
                raise ValueError(f"Different mask stream at step {i}")


def summarize(root, seed, watch=False):
    path = root / str(seed)
    data = {a: read(path, a) for a in ARMS if (path / a / "config.json").exists()}
    check_pair(data)
    if watch:
        sample_gpu(
            path,
            {a: v for a, v in data.items() if not (path / a / "done.json").exists()},
        )
    cfgs = {}
    scores = {}
    series = {}
    for a in ARMS:
        d = path / a
        info = scores[a] = {"status": "queued", "step": 0}
        series[a] = []
        if a not in data:
            if (path / f"{a}.exit").exists():
                info["status"] = "failed"
            continue
        cfg, rows = data[a]
        if cfg["seed"] != seed:
            raise ValueError("Wrong seed directory")
        cfgs[a] = cfg
        series[a] = [rows[i] for i in sorted(rows)]
        info.update(status="running", step=max(rows, default=0))
        valid = [v for v in series[a] if "val/bits" in v]
        if valid:
            info.update(
                last_bits=valid[-1]["val/bits"],
                last_accuracy=valid[-1]["val/accuracy"],
                last_eval=valid[-1]["step"],
            )
        speed = [
            r["speed/tok_s"]
            for r in series[a]
            if "speed/tok_s" in r and r["step"] >= 100
        ]
        if speed:
            info.update(
                median_tok_s=statistics.median(speed),
                peak_gib=max(r.get("memory/allocated_gib", 0) for r in series[a]),
            )
        if not (d / "done.json").exists():
            if (path / f"{a}.exit").exists():
                info["status"] = "failed"
            continue
        done = json.loads((d / "done.json").read_text())
        if (
            done["steps"] != cfg["steps"]
            or done["stream"] != rows[cfg["steps"]]["stream"]
            or done["bits"] != info["last_bits"]
            or done["accuracy"] != info["last_accuracy"]
        ):
            raise ValueError("Training ledger mismatch")
        info["status"] = "trained"
        holdfile = path / f"holdout_{a}.json"
        if not holdfile.exists():
            continue
        h = json.loads(holdfile.read_text())
        native = h[a + "_" + cfg["forward"]]
        common = h[a + "_bf16"]
        info.update(
            status="complete",
            holdout_bits=native["bits"],
            holdout_accuracy=native["accuracy"],
            common_bits=common["bits"],
            common_accuracy=common["accuracy"],
            holdout_stream=h["stream"],
            holdout_targets=native["targets"],
            documents=h["documents"],
        )
    return {"configs": cfgs, "summary": scores, "series": series}


def averages(views):
    ready = [
        v
        for v in views.values()
        if all(r["status"] == "complete" for r in v["summary"].values())
    ]
    if not ready:
        return None
    summary = {}
    series = {}
    for a in ARMS:
        finals = [v["summary"][a] for v in ready]
        row = summary[a] = {
            "status": f"{len(ready)} paired seeds",
            "step": finals[0]["step"],
        }
        for key in (
            "last_bits",
            "last_accuracy",
            "holdout_bits",
            "holdout_accuracy",
            "common_bits",
            "common_accuracy",
            "median_tok_s",
            "peak_gib",
        ):
            vals = [r[key] for r in finals]
            row[key] = statistics.mean(vals)
            row[key + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
            deltas = [v["summary"][a][key] - v["summary"]["bf16"][key] for v in ready]
            row[key + "_paired"] = deltas
            row[key + "_paired_sd"] = (
                statistics.stdev(deltas) if len(deltas) > 1 else None
            )
        # Average by matching update. Telemetry sampling times differ across runs.
        by_step = [{r["step"]: r for r in v["series"][a]} for v in ready]
        series[a] = []
        for i in sorted(set.intersection(*(set(s) for s in by_step))):
            keys = set.intersection(*(set(s[i]) for s in by_step))
            series[a].append(
                {
                    k: statistics.mean(s[i][k] for s in by_step)
                    for k in keys
                    if k != "stream" and not k.startswith("gpu/")
                }
            )
    return {"summary": summary, "series": series, "configs": {}}


def build(root, seeds, watch=False):
    views = {str(s): summarize(root, s, watch) for s in seeds}
    recipes = [c for v in views.values() for c in v["configs"].values()]
    if not recipes:
        raise ValueError("No configured runs")
    shared = [
        {
            k: x
            for k, x in check_recipe(c["arm"], c).items()
            if k not in ("initial", "seed", "data_offsets")
        }
        for c in recipes
    ]
    if any(x != shared[0] for x in shared):
        raise ValueError("Different recipes across seeds")
    tests = {
        (r["holdout_stream"], r["holdout_targets"], r["documents"])
        for v in views.values()
        for r in v["summary"].values()
        if r["status"] == "complete"
    }
    if len(tests) > 1:
        raise ValueError("Independent holdout mismatch")
    for field in ("initial", "data_offsets"):
        hashes = {c[field] for c in recipes}
        if len(hashes) != len({c["seed"] for c in recipes}):
            raise ValueError("Repeated seed or stream")
    avg = averages(views)
    if avg:
        views["mean"] = avg
    return {"views": views, "cfg": recipes[0], "arms": list(ARMS)}


def run(root, seeds, watch, log_wandb):
    while True:
        data = build(root, seeds, watch)
        summary = {k: v["summary"] for k, v in data["views"].items()}
        states = [summary[str(s)][a]["status"] for s in seeds for a in ARMS]
        done = all(v == "complete" for v in states)
        failed = "failed" in states or any(
            p.read_text().strip() not in ("", "0") for p in root.glob("worker-*.exit")
        )
        atomic(root / "scores.json", json.dumps(summary, indent=2, allow_nan=False))
        render(data, root / "index.html", refresh=watch and not done and not failed)
        if failed:
            raise RuntimeError("A training or evaluation worker failed. See run logs.")
        if done or not watch:
            break
        time.sleep(15)
    if done:
        (root / "results.json.gz").write_bytes(
            gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0)
        )
        if log_wandb:
            for seed in seeds:
                path = root / str(seed)
                offline(
                    path,
                    {a: read(path, a) for a in ARMS if not (path / a).is_symlink()},
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[841, 842, 843])
    p.add_argument("--watch", action="store_true")
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args()
    run(args.root.resolve(), args.seeds, args.watch, args.wandb)
