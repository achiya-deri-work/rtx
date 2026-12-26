"""Validate masked dense runs and rebuild matched-clock, memory and update tables."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from . import report_masked_e128 as paired
from .plot_masked_e128 import dashboard

ROOT = Path("docs/nvfp4_goal/masked_dense")
SHAPES = {512: (1280, 6), 1024: (2560, 8)}
TOKENS = 8192


def verify(d, opt, seed, *, width, screen):
    hidden, depth = SHAPES[width]
    params = width * 259 + depth * (width * (4 * width + 3 * hidden + 2) + 128)
    assert d["params"] == params and d["screen"] == screen
    assert d["recipe"] == {
        "qk_norm": "rms",
        "attention": "bidirectional_bf16",
        "A": "mxfp8",
        "B": "nvfp4",
        "width": width,
        "depth": depth,
        "hidden": hidden,
        "head_dim": 64,
        "tokens": TOKENS,
    }
    paired.verify_pair(d, opt, seed, TOKENS)


def aggregate(width, records):
    curves, timings, _, summary = records
    for result in summary:
        opt = result["optimizer"]
        tail = [r for r in curves if r["optimizer"] == opt and r["step"] >= 1221]
        end = [r for r in tail if r["step"] == 1500]
        assert len(tail) == 12 and len(end) == 3
        row = {"width": width, **result}
        for tag, points in (("last4", tail), ("end", end)):
            for key in (
                "mx_loss",
                "nv_loss",
                "mx_acc",
                "nv_acc",
                "loss_delta",
                "time_loss_delta",
                "time_acc_pp",
            ):
                values = [p[key] for p in points]
                row[f"{tag}_{key}"] = mean(values) if None not in values else None
        for precision in ("mx", "nv"):
            group = [
                r
                for r in timings
                if r["optimizer"] == opt and r["precision"] == precision
            ]
            assert len(group) == 3
            for key in (
                "wall_ms_p50",
                "f_ms_p50",
                "b_ms_p50",
                "opt_ms_p50",
                "resident_mib",
                "setup_peak_mib",
            ):
                row[f"{precision}_{key}"] = median(r[key] for r in group)
        # A common optimizer of duration c meets the target if
        # (mx_body + c) / (nv_body + c) >= 1.30, assuming both bodies stay fixed.
        mx, nv = (
            row[f"{arm}_f_ms_p50"] + row[f"{arm}_b_ms_p50"] for arm in ("mx", "nv")
        )
        row["body_ratio"] = mx / nv
        row["common_optimizer_budget_ms"] = (mx - 1.3 * nv) / 0.3
        yield row


def report(root, corpus=None):
    same_data = {}
    results = []
    for width, (hidden, depth) in SHAPES.items():
        folder = root / f"d{width}"
        raw = (folder / "plans.json").read_bytes()
        plans = json.loads(raw)
        assert plans["width"] == width and plans["tokens"] == TOKENS
        for name in ("qkv", "out", "situ"):
            plan = plans[name]
            if "source" in plan:
                src = json.loads(Path(plan["source"]).read_text())
                assert (src["m"], src["d"], src["n"]) == (
                    TOKENS,
                    width,
                    width * (3 if name == "qkv" else 1),
                )
                assert all(plan[key] == src[key] for key in ("mx", "nv"))
            else:
                assert len(plan["observations"]) == plan["nv_trials"] == 8
                assert any(
                    r["config"] == plan["nv"] and r["outcome"]["status"] == "ok"
                    for r in plan["observations"]
                )
                assert any(r["config"] == plan["mx"] for r in plan["mx_trials"])
        for seed in paired.SEEDS:
            run = json.loads((folder / f"adamw{seed}.json").read_text())
            data = (run["data"], run["validation"], run["task"])
            assert same_data.setdefault(seed, data) == data
        verify_run = partial(verify, width=width, screen=sha256(raw).hexdigest())
        records = paired.report(folder, corpus, tokens=TOKENS, verify_run=verify_run)
        dashboard(
            folder,
            records,
            model=f"Dense D{width}",
            tokens="8K",
            architecture=f"{depth} D{width} blocks · H{hidden} SiTU · 16 samples",
            protocol="../protocol.md",
        )
        results.extend(aggregate(width, records))
    paired.write(root / "models.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    report(args.root, args.corpus)
