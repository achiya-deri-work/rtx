"""Report matched optimizer coverage runs from ROOT/{A,B,C,D,E}-SEED."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmarks.sparse_mlm_report import read


ARMS = {
    "A": "AdamW",
    "B": "Expert Muon",
    "C": "Expert + Q/K/V/O Muon",
    "D": "AdamW + interfaces",
    "E": "Expert + Q/K/V/O Muon + interfaces",
}
PAIRS = ("BA", "CB", "CA", "DA", "EC", "ED")
CONTROLS = (
    "seed", "initial_shared", "validation", "corpus_sha256", "data_offsets", "source",
    "tokens", "steps", "eval_every", "peak_lr", "assignment_sequences", "sinkhorn_tokens",
    "forward", "backward", "attention", "warp_norm", "qkv", "swiglu_pack", "outer_scales",
    "inverse_pack", "combine_norm",
)


def load(root):
    runs = {}
    for path in sorted(root.glob("[ABCDE]-[0-9]*/swiglu/config.json")):
        directory = path.parents[1]
        cfg, history = read(directory, "swiglu")
        arm, seed = cfg["optimizer_study"], cfg["seed"]
        if directory.name != f"{arm}-{seed}" or cfg["dense_interfaces"] != (arm in "DE"):
            raise ValueError(f"Unexpected arm in {directory}")
        if not history:
            continue
        output = directory.with_suffix(".json")
        score = json.loads(output.read_text()) if output.exists() else None
        if score and (score["training"]["stream"] != history[cfg["steps"]]["stream"]
                      or score["optimizer_study"] != arm or score["controls"]["seed"] != seed):
            raise ValueError(f"Stale held-out results for {directory}")
        peers = runs.setdefault(seed, {})
        for other, (ref, prev, result) in peers.items():
            if (any(cfg[k] != ref[k] for k in CONTROLS)
                    or history[0]["val/loss"] != prev[0]["val/loss"]
                    or any(history[i].get("stream") != prev[i].get("stream")
                           for i in history.keys() & prev.keys()
                           if "stream" in history[i] and "stream" in prev[i])
                    or (result and score and score["holdout_stream"] != result["holdout_stream"])):
                raise ValueError(f"Unmatched controls for {seed} {other}/{arm}")
        peers[arm] = (cfg, history, score)
    return runs


def update_ratios(path):
    groups = {"expert": [], "attention": [], "interface": []}
    with path.open() as f:
        for row in csv.DictReader(f):
            name = row["name"]
            if ".expert_" in name and name.endswith(("_gate", "_up", "_down")):
                group = "expert"
            elif name.endswith((".q.weight", ".k.weight", ".v.weight", ".out.weight")):
                group = "attention"
            elif name in ("input_proj.weight", "output_proj.weight"):
                group = "interface"
            else:
                continue
            groups[group].append(float(row["update_over_weight"]))
    if len(groups["expert"]) != 1440 or len(groups["attention"]) != 32:
        raise ValueError(f"Incomplete matrix log in {path}")
    return " | ".join(f"{median(g):.3e}" if g else "—" for g in groups.values())


def report(root):
    runs = load(root)
    lines = [
        "# Sparse encoder optimizer comparison", "",
        "Each row uses the latest completed validation. Held-out scores use the final "
        "checkpoint on separate documents with sequence routing. Throughput includes training "
        "steps only. GPU assignments vary across seeds.", "",
        "| Seed | Arm | GPU | Step | Val loss | Val acc | Held-out loss | Held-out acc | kTok/s | Peak GiB | First ≤0.70 (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for seed, peers in sorted(runs.items()):
        for arm, (cfg, history, score) in sorted(peers.items()):
            steps = sorted(i for i, r in history.items() if "val/loss" in r)
            i = steps[-1]
            r = history[i]
            hit = next((history[s]["speed/train_s"] for s in steps if s and history[s]["val/loss"] <= 0.7), None)
            final = score["sequence"] if score else None
            heldout = f"{final['loss']:.5f} | {final['accuracy']:.3%}" if final else "— | —"
            speed = f"{r['tokens']/r['speed/train_s']/1000:.1f}" if i else "—"
            peak = f"{r['memory/allocated_gib']:.2f}" if i else "—"
            time = f"{hit:.1f}" if hit else "—"
            lines.append(f"| {seed} | {arm} · {ARMS[arm]} | {cfg['device']} | {i} | {r['val/loss']:.5f} | "
                         f"{r['val/accuracy']:.3%} | {heldout} | {speed} | {peak} | {time} |")
            if i:
                ratios = update_ratios(root / f"{arm}-{seed}/swiglu/matrices-{i}.csv")
                rms = mean(r[f"layer{j}/residual_rms"] for j in range(cfg["depth"]))
                entropy = mean(r[f"layer{j}/router_entropy"] for j in range(cfg["depth"]))
                details.append(f"| {seed} | {arm} | {i} | {ratios} | {r['train/grad_norm']:.3f} | "
                               f"{rms:.4f} | {entropy:.4f} |")
    lines += ["", "The time threshold uses the first validation checkpoint at or below "
              "0.70 nats per masked byte, sampled every 500 steps.", "",
              "## Matched final differences", "",
              "Each difference uses only seeds with both held-out scores. Lower loss and higher "
              "accuracy favor the first arm. Accuracy differences are in percentage points.", "",
              "| Arms | Paired seeds | Mean Δ loss | Individual Δ loss | Mean Δ accuracy |",
              "|---|---|---:|---|---:|"]
    for a, b in PAIRS:
        values = {}
        for seed, peers in sorted(runs.items()):
            if all(k in peers and peers[k][2] for k in (a, b)):
                x, y = (peers[k][2]["sequence"] for k in (a, b))
                values[seed] = (x["loss"] - y["loss"], x["accuracy"] - y["accuracy"])
        if values:
            loss, acc = zip(*values.values())
            lines.append(f"| {a} − {b} | {', '.join(map(str, values))} | {mean(loss):+.5f} | "
                         f"{', '.join(f'{x:+.5f}' for x in loss)} | {100*mean(acc):+.3f} |")
    lines += ["", "## Latest diagnostics", "",
              "Ratios are medians of individual FP32 master update norms divided by pre-step "
              "weight norms. Gradient norm averages the latest training log interval. Residual "
              "RMS and routing entropy average the eight layers on the fixed validation probe.", "",
              "| Seed | Arm | Step | Expert ratio | Q/K/V/O ratio | Interface ratio | Grad norm | Residual RMS | Routing entropy |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|", *details]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(report(parser.parse_args().root), end="")
