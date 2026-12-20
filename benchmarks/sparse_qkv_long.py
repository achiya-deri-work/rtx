"""Evaluate the saved 303M QKV factorial study and compare paired runs."""

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.eval_sparse_mlm import heldout
from benchmarks.sparse_mlm_report import read
from benchmarks.sparse_outer import prepare_evaluation
from benchmarks.train_byte_attention import IGNORE
from benchmarks.train_decoder import _atomic_json, _sha256
from benchmarks.train_sparse_mlm import (
    LENGTH,
    TOKENS,
    Encoder,
    configure_qkv,
    fingerprint,
)

SEEDS = (841, 842, 843)
ARMS = {
    "A": ("bf16", False),
    "B": ("bf16", True),
    "C": ("vector", False),
    "D": ("vector", True),
}
STEPS = (3000, 6000, 9000, 12000)


def study_run(root, seed, arm):
    path = root / str(seed) / arm
    cfg, history = read(path, "swiglu")
    done = json.loads((path / "swiglu/done.json").read_text())
    flags = (cfg.get("qkv", "bf16"), cfg.get("warp_norm", False))
    if (
        flags != ARMS[arm]
        or cfg["seed"] != seed
        or cfg["steps"] != STEPS[-1]
        or cfg["outer_scales"] != "hybrid"
        or cfg["attention"] != "mxfp8"
        or cfg["execution"] != "compact"
        or cfg["arm"] != "swiglu"
        or done["steps"] != cfg["steps"]
        or done["stream"] != history[STEPS[-1]]["stream"]
        or any(
            history[s]["outer/range_violations"] for s in range(0, STEPS[-1] + 1, 500)
        )
    ):
        raise ValueError(f"Invalid recipe or completion for {path}")
    return path, cfg, history, done


@torch.no_grad()
def score(model, batches):
    rows = []
    for ids, labels in batches:
        logits = model(ids, None, None)
        rows.append(
            torch.stack(
                (
                    F.cross_entropy(logits, labels, reduction="sum") / math.log(2),
                    (logits.argmax(-1) == labels).sum(),
                    (labels != IGNORE).sum(),
                )
            )
        )
    values = torch.stack(rows).cpu().double()
    bits, hits, count = values.sum(0).tolist()
    return {
        "bits": bits / count,
        "accuracy": hits / count,
        "targets": int(count),
        "pools": values.tolist(),
    }


@torch.no_grad()
def evaluate(root, corpus, device):
    checksum = _sha256(corpus)
    data = np.load(corpus, mmap_mode="r")
    for seed in SEEDS:
        for arm, (mode, warp) in ARMS.items():
            directory = root / str(seed) / arm
            recipe = json.loads((directory / "swiglu/config.json").read_text())
            if recipe["device"] != str(device):
                continue
            path, cfg, history, _ = study_run(root, seed, arm)
            if cfg["corpus_sha256"] != checksum:
                raise ValueError("Unexpected corpus")
            batches = list(heldout(data, cfg))
            stream = fingerprint(t for pair in batches for t in pair)
            docs = len(batches) * TOKENS // LENGTH
            batches = [(ids.cuda(), labels.cuda()) for ids, labels in batches]
            scores = {}
            for step in (*STEPS, "best"):
                name = "best" if step == "best" else f"step-{step}"
                ckpt = torch.load(
                    path / "swiglu" / f"{name}.pt",
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
                ix = ckpt["step"]
                if (
                    ckpt["config"] != cfg
                    or (
                        step != "best"
                        and (ix != step or ckpt["stream"] != history[ix]["stream"])
                    )
                    or (step == "best" and ckpt["bits"] != history[ix]["val/bits"])
                ):
                    raise ValueError(f"Unexpected checkpoint {path} {name}")
                if str(ix) in scores:
                    scores[name] = scores[str(ix)]
                    continue
                model = Encoder("silu", "nvfp4", attention="mxfp8")
                model.load_state_dict(ckpt["model"])
                model.cuda().eval()
                outer = prepare_evaluation(model)
                configure_qkv(model, mode, warp_norm=warp)
                native = score(model, batches)
                if mode != "bf16":
                    configure_qkv(model, "bf16", warp_norm=warp)
                    common = score(model, batches)
                else:
                    common = native
                outer.check()
                if native["targets"] != common["targets"]:
                    raise ValueError("Common and native target counts differ")
                scores[str(step)] = {"step": ix, "native": native, "bf16_qkv": common}
                print(seed, arm, name, native["bits"], common["bits"], flush=True)
                del model, outer, ckpt
            _atomic_json(
                path / "scores.json",
                {"stream": stream, "documents": docs, "scores": scores},
            )


def paired_run(root, seed):
    controls = None
    runs = {}
    for arm in ARMS:
        path, cfg, history, done = study_run(root, seed, arm)
        held = json.loads((path / "scores.json").read_text())
        signature = (
            {k: v for k, v in cfg.items() if k not in ("device", "qkv", "warp_norm")},
            [
                (s, r["train/lr"], r["train/mask"])
                for s, r in sorted(history.items())
                if "train/lr" in r
            ],
            [
                (s, r["stream"], r["tokens"])
                for s, r in sorted(history.items())
                if "val/bits" in r
            ],
            held["stream"],
            held["documents"],
        )
        if controls is None:
            controls = signature
        if signature != controls:
            raise ValueError(f"Control mismatch in {seed}/{arm}")
        validation = [
            {
                "step": s,
                "seconds": r.get("speed/train_s", 0),
                "bits": r["val/bits"],
                "accuracy": r["val/accuracy"],
            }
            for s, r in sorted(history.items())
            if "val/bits" in r
        ]
        if [r["step"] for r in validation] != list(range(0, STEPS[-1] + 1, 500)):
            raise ValueError("Unexpected validation cadence")
        if any(a["seconds"] >= b["seconds"] for a, b in itertools.pairwise(validation)):
            raise ValueError("Missing elapsed times")
        final = held["scores"][str(STEPS[-1])]
        if (
            any(
                row[mode]["targets"] != 32351
                for row in held["scores"].values()
                for mode in ("native", "bf16_qkv")
            )
            or held["documents"] != 420
        ):
            raise ValueError("Unexpected evaluation denominator")
        # Timing anchors include validation and saving. The final checkpoint
        # precedes the recorded end by one atomic rename and log close.
        folder = path / "swiglu"
        last = (folder / f"step-{STEPS[-1]}.pt").stat().st_mtime
        anchors = [0.0] + [
            done["wall_seconds"] + ((folder / f"step-{s}.pt").stat().st_mtime - last)
            for s in STEPS
        ]
        if any(a >= b for a, b in itertools.pairwise(anchors)):
            raise ValueError("Checkpoint timestamps must preserve their original order")
        for row in validation:
            row["wall_estimate"] = float(np.interp(row["step"], (0, *STEPS), anchors))
        runs[arm] = {
            "initial": cfg["initial"],
            "stream": done["stream"],
            "holdout_stream": held["stream"],
            "validation_stream": cfg["validation"],
            "data_offsets": cfg["data_offsets"],
            "source": cfg["source"],
            "corpus_sha256": cfg["corpus_sha256"],
            "allocation_retries": done["allocation_retries"],
            "best_step": held["scores"]["best"]["step"],
            "common_accuracy": final["bf16_qkv"]["accuracy"],
            "inference_delta": final["native"]["bits"] - final["bf16_qkv"]["bits"],
            "device": cfg["device"],
            "validation": validation,
            "native": final["native"]["bits"],
            "common": final["bf16_qkv"]["bits"],
            "accuracy": final["native"]["accuracy"],
            "validation_bits": done["bits"],
            "train_seconds": done["train_seconds"],
            "wall_seconds": done["wall_seconds"],
            "peak_allocated": done["peak_allocated"],
            "checkpoints": {
                k: {mode: v[mode]["bits"] for mode in ("native", "bf16_qkv")}
                for k, v in held["scores"].items()
            },
        }
    # Curves use active training time. Never extrapolate past the earliest finish.
    budget = min(v["train_seconds"] for v in runs.values())
    wall_budget = min(v["wall_seconds"] for v in runs.values())
    for run in runs.values():
        curve = run["validation"]
        time = [r["seconds"] for r in curve]
        wall = [r["wall_estimate"] for r in curve]
        run["matched_wall_seconds"] = wall_budget
        run["matched_wall_val_bits"] = float(
            np.interp(wall_budget, wall, [r["bits"] for r in curve])
        )
        run["matched_wall_step"] = float(
            np.interp(wall_budget, wall, [r["step"] for r in curve])
        )
        run["matched_seconds"] = budget
        run["matched_time_val_bits"] = float(
            np.interp(budget, time, [r["bits"] for r in curve])
        )
        run["matched_time_step"] = float(
            np.interp(budget, time, [r["step"] for r in curve])
        )
    return runs


def summarize(root):
    seeds = {s: paired_run(root, s) for s in SEEDS}
    metrics = (
        "native",
        "common",
        "accuracy",
        "validation_bits",
        "train_seconds",
        "wall_seconds",
        "peak_allocated",
        "matched_time_val_bits",
        "matched_wall_val_bits",
        "common_accuracy",
        "inference_delta",
    )
    summary = {}
    for a, b in ("AB", "AC", "AD", "BD", "CD"):
        pairs = {}
        for key in metrics:
            left, right = ([row[arm][key] for row in seeds.values()] for arm in (a, b))
            diffs = [y - x for x, y in zip(left, right, strict=True)]
            pairs[key] = {
                "baseline": statistics.mean(left),
                "candidate": statistics.mean(right),
                "deltas": diffs,
                "mean_delta": statistics.mean(diffs),
                "sample_sd": statistics.stdev(diffs),
            }
        summary[b + "-" + a] = pairs
    _atomic_json(root / "comparison.json", {"seeds": seeds, "summary": summary})
    template = Path(__file__).with_name("sparse_qkv_curves.html").read_text()
    payload = json.dumps(seeds, allow_nan=False).replace("</", "<\\/")
    (root / "curves.html").write_text(template.replace("/*SEEDS*/", payload))
    print(json.dumps(summary["D-A"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--device", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.device is None:
        summarize(args.root)
    else:
        if args.corpus is None:
            parser.error("--corpus required for evaluation")
        with torch.cuda.stream(torch.cuda.Stream()):
            evaluate(args.root, args.corpus, args.device)
