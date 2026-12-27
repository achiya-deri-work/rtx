"""Check Sinkhorn history schedule search, paired updates and CUDA graph traces."""

import argparse
import gzip
import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from .report_e32_stack import distribution
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval

ROOT = Path("docs/nvfp4_goal/masked_e32")
DEST = ROOT / "stack/history"
ARMS = ("mx", "nv", "mx_stage", "nv_stage")
SIZES = (8192, 16384, 32768)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_digest(filename):
    # The E32 study predates the compact Sinkhorn kernels. Check its measured
    # kernel sources even when reproducing the report from a newer checkout.
    if filename in ("routing_sequence.py", "routing_sequence_grad.py"):
        source = DEST / "source" / (filename + ".gz")
        return sha256(gzip.decompress(source.read_bytes())).hexdigest()
    root = "rtx/kernels" if filename.startswith("routing_") else "benchmarks"
    return digest(Path(root) / filename)


def screen(folder, board):
    device = None
    for name in ("seqhist", "seqone"):
        records = json.loads((folder / f"{name}{board}.json").read_bytes())
        assert set(records) == set(map(str, SIZES))
        if name == "seqhist":
            plans = {f"{g}_{c}" for g in (1, 2, 4) for c in (0, 1, 2, 4, 8, 16)}
        else:
            plans = {f"{g}_{c}_True" for g in (2, 4, 8) for c in (0, 2, 4, 8, 16)} | {
                "4_0"
            }
        for n in SIZES:
            row = records[str(n)]
            assert row["geometry"] == [n, 32, 4, 512, 5, 128, 4, True]
            device = device or row["device"]
            assert row["device"] == device and row["torch"] == "2.15.0+cu132"
            assert set(row["us"]) == plans | {"base"}
            for key, t in row["us"].items():
                assert len(t) == 24 and min(t) > 0 and np.isfinite(t).all()
                yield {
                    "board": board,
                    "device": device,
                    "search": name,
                    "tokens": n,
                    "schedule": key,
                    "median_us": median(t),
                    "p95_us": np.quantile(t, 0.95),
                    "p99_us": np.quantile(t, 0.99),
                    "speed": median(row["us"]["base"]) / median(t),
                }


def timing(folder, board, name):
    from .compare_masked_updates import order, paired

    opt = ("adamw", "muon")[board]
    path = ROOT / "out_mean" / f"{opt}741.json"
    reference = json.loads(path.read_bytes())
    doc = json.loads((folder / f"{name}{board}.json").read_bytes())
    assert doc["meta"] == reference["meta"] and doc["archive"] == digest(path)
    assert doc["source"]["routing_sequence_grad.py"] == source_digest(
        "routing_sequence_grad.py"
    )
    assert doc["plan"] == [8, 0, True] and doc["reverse"] == (
        bool(board) ^ (name == "seqagain")
    )
    if name == "seqagain":
        assert doc["runtime"] is True
        for filename, code in doc["source"].items():
            assert source_digest(filename) == code
    assert [c["step"] for c in doc["checks"]] == [12, 140, 268, 396, 524]
    rows = doc["rows"]
    assert [r["key"] for r in rows] == [
        k for i in range(4) for k in order(ARMS, i, doc["reverse"])
    ]
    for a, b in combinations(ARMS, 2):
        assert doc["pairs"][f"{a}_to_{b}"] == paired(rows, a, b)
    for k in ARMS:
        old = k.removesuffix("_stage")
        label = "mx" if old == "mx" else "qko_dx"
        assert doc["history"][k] == reference["history"][label][:524]
        assert doc["checks"][0]["scores"][k] == reference["checks"][0]["scores"][label]
        assert all(c["scores"][k] == c["scores"][old] for c in doc["checks"])
        samples = [r for r in rows if r["key"] == k]
        assert [(r["group"], r["step"]) for r in samples] == [
            (i // 4, 44 + 32 * i) for i in range(16)
        ]
        entry = {"board": board, "opt": opt, "run": name, "arm": k}
        for field in ("wall_ms", "gpu_ms"):
            entry.update(distribution([r[field] for r in samples], field))
        for i, field in enumerate(("fwd_ms", "bwd_ms", "optimizer_ms")):
            entry.update(distribution([r["phase_ms"][i] for r in samples], field))
        for field in ("resident", "peak"):
            entry[field + "_MiB"] = doc["setup"][k][field] / 2**20
        gain = paired(rows, old, k)
        entry.update(
            vs_mx=paired(rows, "mx" if k == old else "mx_stage", k)["speed"],
            vs_old=gain["speed"],
            groups_won=sum(s > 1 for s in gain["groups"]),
        )
        yield entry


def attribution(path, board):
    for arm, _, rows in graphs(path, "updated"):
        calls = defaultdict(list)
        for r in rows:
            calls[r[-1]].append(r)
        assert len(calls) == 12 and arm in ("nv", "nv_stage")
        for step, batch in enumerate(calls.values(), 13):
            times, gap = interval(batch)
            cols = [
                i
                for i, r in enumerate(batch)
                if clean(r[3]).endswith(("FixedColumns", "ColumnGradient"))
            ]
            flat = [
                i for i, r in enumerate(batch) if clean(r[3]).endswith("flatFlatRows")
            ]
            assert len(cols) == len(flat) == 60
            for phase, idx in (("forward", cols[:30]), ("backward", cols[30:])):
                new = phase == "backward" and arm == "nv_stage"
                suffix = "ColumnGradient" if new else "FixedColumns"
                assert all(clean(batch[i][3]).endswith(suffix) for i in idx)
                geometry = {batch[i][4:7] for i in idx}
                assert len(geometry) == 1
                regs, blocks, threads = geometry.pop()
                assert (blocks, threads) == ((64, 256) if new else (128, 128))
                yield {
                    "board": board,
                    "arm": arm,
                    "step": step,
                    "phase": phase,
                    "kernel": suffix,
                    "registers": regs,
                    "blocks": blocks,
                    "threads": threads,
                    "calls": len(idx),
                    "column_us": sum(times[i] for i in idx) / 1000,
                    "median_call_us": median([times[i] for i in idx]) / 1000,
                    "all_sinkhorn_us": sum(times[i] for i in cols + flat) / 1000,
                    "graph_ms": (sum(times) + gap) / 1e6,
                }


def report(src, out, traces=None):
    out.mkdir(parents=True, exist_ok=True)
    screens = [s for i in (0, 1) for s in screen(src, i)]
    assert len({s["device"] for s in screens}) == 2
    timings = []
    for i in (0, 1):
        first, second = [
            json.loads((src / f"{tag}{i}.json").read_bytes())
            for tag in ("seqstep", "seqagain")
        ]
        assert first["checks"] == second["checks"]
        assert all(
            s["device"] == first["meta"]["device"] for s in screens if s["board"] == i
        )
        for tag in ("seqstep", "seqagain"):
            timings.extend(timing(src, i, tag))
    write(out / "schedules.csv", screens)
    write(out / "updates.csv", timings)
    if traces:
        write(
            out / "profile.csv",
            [s for i in (0, 1) for s in attribution(traces / f"seqtrace{i}.sqlite", i)],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, nargs="?", default=DEST)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--traces", type=Path)
    a = p.parse_args()
    report(a.src, a.out, a.traces)
