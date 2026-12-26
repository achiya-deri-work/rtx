"""Audit H128 operand screens separately from the four-group paired results."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .report_situ_bank_priority import stats


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    screens, paired = [], []
    devices = {}
    check = json.loads((root / "equalcheck.json").read_text())
    assert check["equalizers"] == 3073 and check["finite"] == 65280
    assert check["comparisons"] == 3073 * 65280 and check["mismatches"] == 0
    for path in sorted((root / "runs").glob("*.json")):
        data = json.loads(path.read_text())
        gpu = int(path.stem[-1])
        assert devices.setdefault(gpu, data["uuid"]) == data["uuid"]
        assert data["reverse"] == bool(gpu)
        assert data["shape"] == [128, 256, 4, 768, 128]
        assert data["torch"] == check["torch"]
        base = "nv" if "inline_baseline" in data else "normal-inline"
        assert base == "nv" or path.name.startswith("step")
        for name, info in data["variants"].items():
            counts = info["counts"]
            assert counts["bytes"] == 12058624 and counts["routed"] == 1
            if name.startswith(("td", "dw", "rev", "adjG", "adjBoth", "chain")):
                assert counts["dw_overlap"] == 1
            assert info["nv"] == data["nv"]
            assert data["checks"][name][0] == data["checks"][base][0]
        for key, values in data["checks"].items():
            assert len(values) == 5 and all(
                c > 0.85 and error < 0.6 for c, error in values
            )
            rows = data["screen_ms"][key]
            assert len(rows) == 16
            assert all(
                len(r) == 4 and all(math.isfinite(t) and t > 0 for t in r) for r in rows
            )
            if key == "nv" and base != "nv":
                continue
            t = [1000 * median(a) for a in zip(*rows, strict=True)]
            screens.append(
                {
                    "file": path.name,
                    "optimizer": data["optimizer"],
                    "arm": key,
                    "baseline": base,
                    "forward_us": t[0],
                    "backward_us": t[1],
                    "joint_us": 1000 * median(sum(r[:2]) for r in rows),
                    "optimizer_us": t[2],
                    "update_us": t[3],
                    "bytes": data["capture_bytes"][key],
                }
            )
        if "candidate" in data:
            assert data.get("intervening_bytes", 0) == (
                256 * 1024**2 if path.name.startswith("sweep") else 0
            )
            assert data["candidate"] == (
                "tdD-inline" if path.name.startswith("tdd") else "revBoth-inline"
            )
            assert (
                data["capture_bytes"][data["candidate"]] == data["capture_bytes"]["nv"]
            )
            assert data["optimizer"] == "cute" and data["inline_baseline"] == {
                "routed": 1,
                "bytes": 12058624,
            }
            for key in ("nv", "mx"):
                paired.extend(stats(data, key, path.name, False))
    assert devices[0] == check["device"] and devices[0] != devices[1]
    assert {r["file"] for r in paired} >= {
        f"{name}{i}.json" for name in ("split", "tdd", "sweep") for i in range(2)
    }
    write(root / "screens.csv", screens)
    write(root / "timing.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path("docs/nvfp4_goal/dual_fit")
    )
    report(p.parse_args().root)
