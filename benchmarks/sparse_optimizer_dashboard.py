"""Build a portable dashboard from the five completed 303M optimizer arms."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.sparse_optimizer_report import ARMS, load

MATRIX_FIELDS = ("l2", "rms", "min", "median", "max", "grad_l2", "update_over_weight", "change_over_prior")


def matrix_stats(path):
    groups = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            name = row["name"]
            if name.startswith("blocks."):
                name = name.split(".", 2)[2]
                if name.startswith("expert_"):
                    name = name.rsplit("_", 1)[1]
            groups[name.removesuffix(".weight")].append(row)
    for role, expected in (("q", 8), ("k", 8), ("v", 8), ("out", 8),
                           ("gate", 480), ("up", 480), ("down", 480)):
        if len(groups[role]) != expected:
            raise ValueError(f"Wrong {role} count in {path}")
    return {
        name: {k: median(float(r[k]) for r in rows) for k in MATRIX_FIELDS if rows[0].get(k)}
        for name, rows in groups.items()
    }


def collect(root):
    runs = load(root)
    if len(runs) != 3 or any(set(peers) != set(ARMS) for peers in runs.values()):
        raise ValueError("Expected three complete sets of five arms")
    data = []
    streams = set()
    for seed, peers in sorted(runs.items()):
        for arm, (cfg, history, score) in sorted(peers.items()):
            directory = root / f"{arm}-{seed}" / "swiglu"
            done = json.loads((directory / "done.json").read_text())
            if (not score or done["steps"] != 3000 or score["training"]["tokens"] != 92160000
                    or score["training"]["stream"] != done["stream"]
                    or score["initial_shared"] != cfg["initial_shared"]
                    or score["controls"]["initial"] != cfg["initial"]
                    or cfg["muon_matrices"] != dict(A=0, B=1440, C=1472, D=0, E=1472)[arm]):
                raise ValueError(f"Check completed run {directory}")
            streams.add((score["holdout_stream"], score["documents"], score["sequence"]["targets"]))
            if [s for s, r in history.items() if "val/loss" in r] != list(range(0, 3001, 500)):
                raise ValueError(f"Missing checkpoint data for {directory}")
            points = []
            for step, row in sorted(history.items()):
                point = {"step": step, "sec": row.get("speed/train_s", 0)}
                for key in ("val/loss", "val/accuracy", "train/loss", "train/accuracy",
                            "train/grad_norm", "train/clip_fraction", "speed/tok_s",
                            "memory/allocated_gib", "weights/l2", "train/lr"):
                    if key in row:
                        point[key] = row[key]
                if "val/loss" in row:
                    for field in ("residual_rms", "router_entropy", "router_top1", "route_retention",
                                  "gate_rms", "up_rms", "product_rms", "router_weight_rms"):
                        if f"layer0/{field}" in row:
                            point[field] = [row[f"layer{i}/{field}"] for i in range(8)]
                    point["matrix"] = matrix_stats(directory / f"matrices-{step}.csv")
                points.append(point)
            t = score["training"]
            data.append(dict(
                arm=arm, seed=seed, gpu=cfg["device"], points=points,
                loss=score["sequence"]["loss"], acc=score["sequence"]["accuracy"],
                globalLoss=score["global"]["loss"], globalAcc=score["global"]["accuracy"],
                val=points[-1]["val/loss"], valAcc=points[-1]["val/accuracy"],
                speed=t["train_tok_s"] / 1000, wallSpeed=t["wall_tok_s"] / 1000,
                peak=t["peak_bytes"] / 2**30, seconds=t["train_seconds"],
                crossing=next((p["sec"] for p in points if p.get("val/loss", 10) <= .7), None),
            ))
    if len(streams) != 1:
        raise ValueError("Expected identical held-out documents and masks across runs")
    _, docs, targets = streams.pop()
    return dict(runs=data, documents=docs, targets=targets)


def build(root, output):
    data = json.dumps(collect(root), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*STUDY_DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
