"""Audit the original and tuned dense update replays, then summarize the trace."""

import argparse
import json
import math
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

from .compare_dense_refresh import keys
from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import clean, graphs, write
from .report_masked_dense import ROOT
from .report_masked_profile import interval

DEST = ROOT / "refresh"


def audit(run, plan):
    width, opt = run["width"], run["opt"]
    old = json.loads((ROOT / f"d{width}" / f"{opt}741.json").read_bytes())
    for k in ("init", "validation", "device", "torch"):
        assert old[k] == run[k]
    assert (
        sha256(plan).hexdigest() == run["screen"] and old["screen"] == run["old_screen"]
    )
    assert old["task"] | {"train_bytes": run["task"]["train_bytes"]} == run["task"]
    tags = keys(opt)
    assert set(run["history"]) == set(tags) == set(run["setup"])
    assert [r["step"] for r in run["checks"]] == [12, 140, 268, 396, 524]
    assert [r["key"] for r in run["rows"]] == [
        k for g in range(4) for k in order(tags, g, opt == "adamw")
    ]
    for k in tags:
        seq = run["history"][k]
        assert len(seq) == 524 and all(math.isfinite(t) for line in seq for t in line)
        if not k.endswith("_tuned"):
            arm = "A" if k.startswith("mx") else "B"
            assert seq == old["history"][arm][:524]
        if k.endswith("_batch"):
            for check in run["checks"]:
                assert check["scores"][k] == check["scores"][k[:2]]
        observations = [r for r in run["rows"] if r["key"] == k]
        assert [(r["group"], r["step"]) for r in observations] == [
            (j // 4, 44 + j * 32) for j in range(16)
        ]
    for a, b in combinations(tags, 2):
        assert run["pairs"][a + "_to_" + b] == paired(run["rows"], a, b)


def summarize(folder):
    rows = []
    for width, opt in [(512, "adamw"), (512, "muon"), (1024, "muon")]:
        loc = folder / f"d{width}"
        run = json.loads((loc / f"stack{opt}.json").read_bytes())
        audit(run, (loc / "plans.json").read_bytes())
        for tag in keys(opt):
            seq = [r for r in run["rows"] if r["key"] == tag]
            fields = {
                "wall_ms": [r["wall_ms"] for r in seq],
                "gpu_ms": [r["gpu_ms"] for r in seq],
            }
            for j, field in enumerate(("f_ms", "b_ms", "opt_ms")):
                fields[field] = [r["phase_ms"][j] for r in seq]
            loss, acc = run["checks"][-1]["scores"][tag]
            row = {
                "width": width,
                "optimizer": opt,
                "arm": tag,
                "loss": loss,
                "accuracy": acc,
            }
            for field, vs in fields.items():
                row.update(distribution(vs, field))
            for label in ("peak", "resident"):
                row[label + "_MiB"] = run["setup"][tag][label] / 2**20
            row["paired_speed"] = paired(run["rows"], "mx" + tag[2:], tag)["speed"]
            row["vs_original"] = paired(run["rows"], tag[:2], tag)["speed"]
            rows.append(row)
    return rows


def trace(source):
    for arm, _, rows in graphs(source, "dense"):
        calls = defaultdict(list)
        for r in rows:
            calls[r[-1]].append(r)
        assert len(calls) == 12
        for step, call in enumerate(calls.values(), 13):
            times, gap = interval(call)
            names = [clean(r[3]) for r in call]
            assert names.count("flash_fwd_kernel") == 6
            start = names.index("multi")
            assert names[start - 3].startswith("kernel_Ordered")
            assert names[start + 1] == "lpnorm_cleanup"
            totals = defaultdict(float)
            for i, (name, t) in enumerate(zip(names, times, strict=True)):
                key = "other"
                if i >= start:
                    key = "optimizer"
                elif name.startswith("flash_"):
                    key = (
                        "attention_fwd"
                        if name == "flash_fwd_kernel"
                        else "attention_bwd"
                    )
                elif "Rotary" in name:
                    key = "qk_norm_rope"
                elif name.startswith("kernel_Derivative"):
                    key = "situ_derivative"
                elif name.startswith("kernel_rtxkernels") and (
                    "Gemm" in name
                    or "PrequantGLU" in name
                    or "situ_edenFused" in name
                    or "SplitDW" in name
                ):
                    key = "main_products"
                elif name.startswith("triton_") and (
                    "pow" in name or "mul_sum_view" in name
                ):
                    key = "norm_related"
                totals[key] += t / 1e6
            yield {
                "arm": arm,
                "step": step,
                "kernels": len(call),
                "ms": (sum(times) + gap) / 1e6,
                "gaps": gap / 1e6,
                **dict(sorted(totals.items())),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path)
    p.add_argument("--root", type=Path, default=DEST)
    a = p.parse_args()
    if a.trace:
        data = list(trace(a.trace))
        write(a.root / "profile.csv", data)
        for k in ("mx", "nv"):
            print(
                k,
                {
                    s: round(median(r[s] for r in data if r["arm"] == k), 4)
                    for s in list(data[0])[2:]
                },
            )
    else:
        data = summarize(a.root)
        write(a.root / "updates.csv", data)
        for row in data:
            print(
                *[row[k] for k in ("width", "optimizer", "arm")],
                *[
                    round(row[k], 4)
                    for k in (
                        "wall_ms_p50",
                        "f_ms_p50",
                        "b_ms_p50",
                        "opt_ms_p50",
                        "paired_speed",
                        "vs_original",
                        "loss",
                        "accuracy",
                    )
                ],
            )
