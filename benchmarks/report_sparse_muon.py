"""Audit paired 303M runs and build a standalone per-matrix comparison."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from benchmarks.train_decoder import _atomic_json

ARMS = ("torch", "dion3")


def collect(root, arm):
    folder = root / arm / "swiglu"
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["expert_optimizer"] != arm:
        raise ValueError("Wrong arm")
    train = {}
    valid = {}
    for line in (folder / "metrics.jsonl").read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        step = row["step"]
        if "val/bits" in row:
            if step and not (folder / f"step-{step}.pt").is_file():
                continue
            valid[step] = row
        else:
            train[step] = row
    if not valid:
        raise ValueError("Missing initial evaluation")
    last = max(valid)
    if (folder / "done.json").exists() and last != cfg["steps"]:
        raise ValueError("Final checkpoint missing")
    if list(valid) != [
        0,
        *range(cfg["save_every"], last, cfg["save_every"]),
        *([last] if last else []),
    ]:
        raise ValueError("Checkpoint gap")
    return cfg, valid, {s: r for s, r in train.items() if s <= last}


def audit(runs):
    (a, av, at), (b, bv, bt) = runs
    for key in set(a) | set(b):
        if key not in ("device", "expert_optimizer", "solver") and a.get(key) != b.get(
            key
        ):
            raise ValueError(f"Configuration mismatch at {key}")
    common = sorted(av.keys() & bv.keys())
    for s in common:
        if av[s]["stream"] != bv[s]["stream"]:
            raise ValueError(f"Data or mask mismatch at {s}")
    for t in (at, bt):
        expected = set(range(a["log_every"], common[-1] + 1, a["log_every"]))
        if common[-1]:
            expected.update([1, *common[1:]])
        if {s for s in t if s <= common[-1]} != expected:
            raise ValueError("Missing training log")
    for s in at.keys() & bt.keys():
        for key in ("train/lr", "train/mask", "tokens"):
            if at[s][key] != bt[s][key]:
                raise ValueError(f"Schedule mismatch at {s}")
    return common


def compare_sources(root, reference, candidate):
    """Allow only the additional CLI choice across snapshots of the trainer."""
    if reference == candidate:
        return
    sources = []
    for folder, digest in (("src", reference), ("src2", candidate)):
        raw = (root / folder / "benchmarks" / "train_sparse_mlm.py").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected trainer snapshot")
        sources.append(raw.decode())
    old = '        "--expert-optimizer", choices=("adamw", "dion3", "torch"), default="adamw"'
    new = '        "--expert-optimizer",\n        choices=("adamw", "dion3", "torch", "dion3x2"),\n        default="adamw",'
    if sources[0].replace(old, new) != sources[1]:
        raise ValueError("Trainer differs beyond optimizer CLI")


def build(root, out, arms=ARMS):
    runs = [collect(root, arm) for arm in arms]
    common = audit(runs[:2])
    if len(arms) > 2:
        c, v, t = runs[2]
        compare_sources(root, runs[0][0]["source"], c["source"])
        third = ({**c, "source": runs[0][0]["source"]}, v, t)
        audit((runs[1], third))
        common = audit((runs[0], third))
        common = [s for s in common if s in runs[1][1]]
    cfg = runs[0][0]
    data = []
    names = keys = None
    for arm, (_, valid, train) in zip(arms, runs, strict=True):
        snapshots = {}
        for step in valid:
            with (root / arm / "swiglu" / f"matrices-{step}.csv").open() as f:
                rows = list(csv.DictReader(f))
            labels = [r["name"] + "   " + r["shape"] for r in rows]
            if (
                sum(r["name"].endswith(("_up", "_gate", "_down")) for r in rows)
                != cfg["expert_matrices"]
            ):
                raise ValueError("Missing expert projections")
            fields = list(rows[0])[3:]
            if names is None:
                names, keys = labels, fields
            if names != labels or keys != fields or len(set(names)) != len(names):
                raise ValueError("Logical matrix schema mismatch")
            snapshots[step] = [
                [float(r[k]) if r[k] else None for k in keys] for r in rows
            ]
        data.append({"val": valid, "train": train, "mat": snapshots})
    if any(x["mat"][0] != data[0]["mat"][0] for x in data[1:]):
        raise ValueError("Initial per-matrix statistics differ")
    result = []
    for step in common:
        row = {"step": step, "tokens": step * cfg["tokens"]}
        for k in (
            "val/loss",
            "val/bits",
            "val/accuracy",
            "weights/l2",
            "train/loss",
            "train/grad_norm",
            "speed/train_s",
        ):
            if not step and k not in runs[0][1][step]:
                continue
            for arm, (_, v, t) in zip(arms, runs, strict=True):
                row[f"{arm}/{k}"] = (v[step] if k in v[step] else t[step])[k]
            row[f"delta/{k}"] = row[f"dion3/{k}"] - row[f"torch/{k}"]
            if len(arms) > 2:
                row[f"delta2x/{k}"] = row[f"dion3x2/{k}"] - row[f"torch/{k}"]
        row["stream"] = runs[0][1][step]["stream"]
        result.append(row)
    done = common[-1] == cfg["steps"] and all(
        (root / a / "swiglu" / "done.json").exists() for a in arms
    )
    summary = {
        "matched_through": common[-1],
        "available": {arm: max(v) for arm, (_, v, _) in zip(arms, runs, strict=True)},
        "methods": {
            arm: {k: c[k] for k in ("source", "solver", "device")}
            for arm, (c, _, _) in zip(arms, runs, strict=True)
        },
        "complete": done,
        "config": {
            k: v
            for k, v in cfg.items()
            if k not in ("solver", "device", "expert_optimizer")
        },
        "pairs": result,
    }
    _atomic_json(out / "comparison.json", summary)
    with (out / "paired.tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[-1]))
        writer.writeheader()
        writer.writerows(result)
    (out / "paired.tmp").replace(out / "paired.csv")
    if done:
        records = []
        for arm, (c, v, t) in zip(arms, runs, strict=True):
            last = v[common[-1]]
            records.append(
                {
                    "arm": arm,
                    "initial": c["initial"],
                    "stream": last["stream"],
                    "meta": {
                        **summary["config"],
                        "source": c["source"],
                        "task": "byte MLM",
                    },
                    "common": {"bits": last["val/bits"], "targets": c["targets"]},
                    "curve": [{"step": s, "digest": v[s]["stream"]} for s in common],
                }
            )
        _atomic_json(out / "runs.json", records)
    payload = {
        "cfg": summary["config"],
        "runs": data,
        "keys": keys,
        "names": names,
        "pairs": result,
        "done": done,
    }
    template = Path(__file__).with_suffix(".html").read_text()
    html = template.replace(
        "/*PAYLOAD*/",
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )
    (out / "index.tmp").write_text(html)
    (out / "index.tmp").replace(out / "index.html")
    print(
        "matched",
        common[-1],
        "available",
        [max(v) for _, v, _ in runs],
        "done",
        done,
        flush=True,
    )
    return done


def watch(root, out, arms=ARMS):
    last = None
    while True:
        for arm in arms:
            status = root / f"{arm}.exit"
            if status.exists() and status.read_text().strip() not in ("", "0"):
                raise RuntimeError(f"{arm} stopped, inspect its log")
        flags = [
            (
                len(list((root / a / "swiglu").glob("step-*.pt"))),
                (root / a / "swiglu" / "done.json").exists(),
            )
            for a in arms
        ]
        if flags != last and all(
            (root / a / "swiglu" / "metrics.jsonl").exists()
            and '"val/bits"' in (root / a / "swiglu" / "metrics.jsonl").read_text()
            for a in arms
        ):
            if build(root, out, arms):
                return
            last = flags
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument(
        "--double",
        action="store_true",
        help="Also include the 2x selected-row LR control",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (watch if args.watch else build)(
        args.root, args.output, (*ARMS, "dion3x2") if args.double else ARMS
    )
