"""Check matched byte training trajectories and emit a compact JSON report."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

TASKS = ("bidi", "causal", "causal_gqa")


def read(folder):
    cfg = json.loads((folder / "config.json").read_text())
    rows = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in rows if "train_nll" in r]
    if [r["step"] for r in updates] != list(range(1, cfg["steps"] + 1)):
        raise ValueError(f"incomplete or duplicate steps in {folder}")
    if not all(math.isfinite(r[k]) for r in updates for k in ("train_nll", "grad_norm", "lr")):
        raise ValueError(f"nonfinite training in {folder}")
    curve = {}
    for row in rows:
        if "validation" in row:
            curve[row["step"]] = row["validation"]["bits"]
    last = updates[-1]
    alternate = rows[-1]["alternate_validation"]
    val = last["validation"]
    if val["targets"] != alternate["targets"] or not all(math.isfinite(v) for v in (*curve.values(), alternate["bits"])):
        raise ValueError(f"invalid validation in {folder}")
    return dict(curve=curve, bits=val["bits"], accuracy=val["accuracy"],
                alternate_bits=alternate["bits"], alternate_accuracy=alternate["accuracy"],
                targets=val["targets"], stream_sha256=last["stream_sha256"],
                last_100_nll=mean(r["train_nll"] for r in updates[-100:]),
                peak_grad_norm=max(r["grad_norm"] for r in updates)), cfg


def compare(root, task):
    bf, a = read(root / task / "bf16")
    mx, b = read(root / task / "mx")
    shared = ("seed", "steps", "layers", "tokens", "bound", "lr", "task", "interval", "val_batches",
              "initial_sha256", "parameters", "script_sha256", "corpus_sha256", "validation_start", "torch")
    shared += tuple(k for k in ("head_dim", "git") if k in a or k in b)
    if (a["precision"], b["precision"]) != ("bf16", "mx") or any(a[k] != b[k] for k in shared):
        raise ValueError(f"mismatched runs for {task}")
    if bf["stream_sha256"] != mx["stream_sha256"] or bf["targets"] != mx["targets"]:
        raise ValueError(f"input stream or validation targets changed for {task}")
    return dict(config={k: a[k] for k in shared}, bf16=bf, mx=mx, delta_bits=mx["bits"] - bf["bits"],
                delta_common_bf16_bits=mx["alternate_bits"] - bf["bits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    result = [compare(run, task) for run in args.runs for task in args.tasks]
    print(json.dumps(result, indent=2, allow_nan=False))
