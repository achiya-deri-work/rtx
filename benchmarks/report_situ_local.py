"""Summarize verified replay receipts for dense SiTU schedules."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path
from statistics import median


def profile(path):
    names = {
        "situ_edenFused": "gate",
        "situ_eden_adjointHidden": "hidden",
        "Derivativedirectionpaired_width32": "derivative",
    }
    for i in (0, 1):
        width = 512 * (1 + i)
        before = path / f"before{i}.sqlite"
        db = sqlite3.connect(before.resolve().as_uri() + "?mode=ro", uri=True)
        found = set()
        try:
            for name, us, calls, r, g, b, m in db.execute("""
                SELECT value, SUM(end-start)/12000., COUNT(*)/12.,
                       registersPerThread, gridX, blockX, dynamicSharedMemory
                FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
                GROUP BY shortName, gridX, blockX, registersPerThread, dynamicSharedMemory
                ORDER BY 2 DESC"""):
                for prefix, kind in names.items():
                    if prefix in name:
                        assert kind not in found and calls == (6 if width == 512 else 8)
                        found.add(kind)
                        yield {
                            "width": width,
                            "steps": 12,
                            "kernel": kind,
                            "calls_per_step": calls,
                            "mean_us_per_step": round(us, 4),
                            "grid_x": g,
                            "threads": b,
                            "registers": r,
                            "dynamic_smem_bytes": m,
                        }
        finally:
            db.close()
        assert found == set(names.values())


def updates(path):
    for file in sorted(path.glob("*.json")):
        run = json.loads(file.read_bytes())
        if "pairs" not in run:
            continue
        baseline = run["history"]["x4"]
        assert len(baseline) == 524
        for key in run["setup"]:
            if key != "mx":
                assert run["history"][key] == baseline
                assert all(c["scores"][key] == c["scores"]["x4"] for c in run["checks"])
            windows = [r for r in run["rows"] if r["key"] == key]
            assert len(windows) == 16
            wall = sorted(r["wall_ms"] for r in windows)
            timings = [
                median(col)
                for col in zip(*(r["phase_ms"] for r in windows), strict=True)
            ]
            pair = run["pairs"].get(f"x4_to_{key}")
            yield {
                "source": file.name,
                "width": run["width"],
                "optimizer": run["opt"],
                "arm": key,
                "wall_median_ms": round(median(wall), 5),
                "wall_p95_ms": round(wall[-1], 5),
                "forward_ms": round(timings[0], 5),
                "backward_ms": round(timings[1], 5),
                "optimizer_ms": round(timings[2], 5),
                "peak_mib": round(run["setup"][key]["peak"] / 2**20, 2),
                "vs_mx": round(run["pairs"][f"mx_to_{key}"]["speed"], 6)
                if key != "mx"
                else 1,
                "vs_x4": round(pair["speed"], 6) if pair else "",
                "wins_of_four": sum(v > 1 for v in pair["groups"]) if pair else "",
            }


def write(dest, rows):
    rows = list(rows)
    with dest.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.profile:
        write(args.out / "profile.csv", profile(args.source))
    write(args.out / "updates.csv", updates(args.source))
