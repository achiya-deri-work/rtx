"""Audit the six-call E32 graph screen and the matched 524-update runs."""

import argparse
import json
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_residual import check
from .report_e32_stack import distribution
from .report_e32_traces import write


def screen(folder):
    for board in range(2):
        data = json.loads((folder / f"axdeep{board}.json").read_bytes())
        assert sorted((t["n"], t["sparse"]) for t in data["trials"]) == [
            (n, sparse) for n in (512, 1536) for sparse in (False, True)
        ]
        for t in data["trials"]:
            assert (t["m"], t["d"], t["depth"], t["repeats"]) == (8192, 512, 6, 24)
            assert t["reverse"] == bool(board)
            keys = list(t["pairs"])
            assert keys[0] == "base"
            assert [(r["group"], r["key"]) for r in t["rows"]] == [
                (g, k) for g in range(4) for k in order(keys, g, bool(board))
            ]
            for k, v in t["pairs"].items():
                assert v == paired(t["rows"], "base", k, "event_ms")
                us = [r["event_ms"] * 1000 for r in t["rows"] if r["key"] == k]
                yield {
                    "board": board,
                    "site": "O" if t["n"] == 512 else "QKV",
                    "sparse": t["sparse"],
                    "arm": k,
                    **distribution(us, "us"),
                    "speed": v["speed"],
                    "wins": sum(g > 1 for g in v["groups"]),
                }


def training(folder):
    mx, nv = "mx_side_v4_count", "nv_side_v4_count"
    for board in range(2):
        path = folder / f"eax{board}.json"
        data = json.loads(path.read_bytes())
        check(path, board, data)
        variants = list(data["variants"])
        assert variants[2:4] == [mx, nv]
        assert sorted(data["projection_counts"]) == sorted(variants[4:])
        for key, c in data["projection_counts"].items():
            assert c.get("rotary", 0) == (6 if "rotary" in key else 0)
            assert (c.get("512", 0) >= 6) == ("zero" in key)
            assert (c.get("1536", 0) >= 6) == ("zero" in key and "rotary" not in key)
        rows = data["rows"]

        def phase(k, index, rows=rows):
            return median(s["phase_ms"][index] for s in rows if s["key"] == k)

        target = median(s["wall_ms"] for s in rows if s["key"] == mx) / 1.25
        for key in variants[2:]:
            wall = [s["wall_ms"] for s in rows if s["key"] == key]
            speed = paired(rows, mx, key)
            gain = paired(rows, nv, key)
            yield {
                "optimizer": data["meta"]["opt"],
                "arm": key,
                **distribution(wall, "ms"),
                "forward_ms": phase(key, 0),
                "backward_ms": phase(key, 1),
                "optimizer_ms": phase(key, 2),
                "peak_mib": data["setup"][key]["peak"] / 2**20,
                "vs_mx": speed["speed"],
                "vs_nv": gain["speed"] if key != mx else "",
                "wins": sum(g > 1 for g in gain["groups"]) if key != mx else "",
                "gap_ms": max(0, median(wall) - target) if key != mx else "",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    write(folder / "screen.csv", list(screen(folder)))
    write(folder / "updates.csv", list(training(folder)))
