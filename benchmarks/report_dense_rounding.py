"""Verify paired timing order, fixed histories and the dense rounding ablations."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import write

ROOT = Path("docs/nvfp4_goal")
DEST = ROOT / "masked_dense/refresh/rounding"
FILES = ("rnd512_0", "cfrnd512_0", "cfrnd512_1", "rnd1024_1", "e32rnd0", "e32rnd1")


def summarize(folder, stem):
    record = json.loads((folder / f"{stem}.json").read_bytes())
    board = int(stem[-1])
    routed = stem.startswith("e32")
    if routed:
        keys = ["mx_fast", "nv_fast", "nv_evict", "nv_inline"]
        ctrl = ROOT / f"masked_e32/stack/fast{board}.json"
        assert board == record["grouped"]
        assert record["tokens"] == 8192 and record["steps"] == 524
        assert record["dense_counts"] == {
            "situ": 6,
            "projections": 12,
            "bytes": 6 * (8192 * 512 * 7 // 2 + 2048),
        }
        reverse = bool(board)
    else:
        d = record["width"]
        keys = (
            ["mx", "evict", "both"]
            if stem.startswith("cf")
            else ["mx", "evict", "situ", "projections", "both"]
        )
        opt = ("adamw", "muon")[board]
        assert opt == record["opt"]
        ctrl = ROOT / f"masked_dense/refresh/evict/evict{d}{opt}.json"
        reverse = (board == 0) != stem.startswith("cf")
        depth = {512: 6, 1024: 8}[d]
        assert record["counts"]["both"] == {
            "situ": depth,
            "projections": 2 * depth,
            "bytes": depth * (8192 * d * 5 + 2048),
        }
    original = json.loads(ctrl.read_bytes())
    if routed:
        assert (
            original["ref"] == record["ref"] and original["chosen"] == record["chosen"]
        )
        assert all(
            record["counts"][k] == original["counts"]["nv_fast"] for k in keys[1:]
        )
    else:
        for k in ("device", "init", "validation", "training", "torch", "screen"):
            assert original[k] == record[k]
    assert [r["key"] for r in record["rows"]] == [
        k for group in range(4) for k in order(keys, group, reverse)
    ]
    assert [r["step"] for r in record["checks"]] == [12, 140, 268, 396, 524]
    for left, right in combinations(keys, 2):
        assert (
            paired(record["rows"], left, right) == record["pairs"][f"{left}_to_{right}"]
        )
    for k in keys:
        role = keys[0] if k == keys[0] else keys[1]
        assert (
            len(record["history"][k]) == 524
            and record["history"][k] == original["history"][role]
        )
        for check, ref in zip(record["checks"], original["checks"], strict=True):
            assert check["scores"][k] == ref["scores"][role]
        samples = [r for r in record["rows"] if r["key"] == k]
        assert [(r["group"], r["step"]) for r in samples] == [
            (i // 4, 44 + 32 * i) for i in range(16)
        ]
        row = {"run": stem, "arm": k}
        for field in ("wall_ms", "gpu_ms"):
            row.update(distribution([r[field] for r in samples], field))
        for i, field in enumerate(("fwd_ms", "bwd_ms", "update_ms")):
            row.update(distribution([r["phase_ms"][i] for r in samples], field))
        for field in ("resident", "peak"):
            row[field + "_MiB"] = record["setup"][k][field] / 2**20
        vs = paired(record["rows"], keys[0], k)
        row["vs_mx"] = vs["speed"]
        row["groups_ge_1p30"] = sum(v >= 1.30 for v in vs["groups"])
        row["vs_previous_nv"] = paired(record["rows"], keys[1], k)["speed"]
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    args = p.parse_args()
    rows = [r for stem in FILES for r in summarize(args.root, stem)]
    write(args.root / "updates.csv", rows)
