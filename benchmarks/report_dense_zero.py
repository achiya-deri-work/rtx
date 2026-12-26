"""Rebuild timing and graph evidence for D512 zero-aware MS-EDEN packing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .compare_masked_updates import paired
from .report_e32_traces import graphs, write


def timings(folder):
    for i, opt in enumerate(("adamw", "muon")):
        history = None
        for tag in ("azero", "azeroB", "zreg", "zconfirm"):
            path = folder / f"{tag}{i}.json"
            data = json.loads(path.read_bytes())
            assert data["opt"] == opt and data["width"] == 512
            if history is None:
                history = data["history"]["pairs"]
            assert len(history) == 524
            assert [r["step"] for r in data["checks"]] == [12, 140, 268, 396, 524]
            for key in data["setup"]:
                if key != "mx":
                    assert data["history"][key] == history
                    assert all(
                        c["scores"][key] == c["scores"]["pairs"] for c in data["checks"]
                    )
                rows = [r for r in data["rows"] if r["key"] == key]
                assert len(rows) == 16
                control = paired(data["rows"], "pairs", key)
                mx = paired(data["rows"], "mx", key)
                if key != "mx":
                    assert mx == data["pairs"]["mx_to_" + key]
                yield {
                    "source": path.name,
                    "opt": opt,
                    "key": key,
                    "wall_ms": median(r["wall_ms"] for r in rows),
                    "forward": median(r["phase_ms"][0] for r in rows),
                    "backward": median(r["phase_ms"][1] for r in rows),
                    "optimizer": median(r["phase_ms"][2] for r in rows),
                    "peak_mib": data["setup"][key]["peak"] / 2**20,
                    "vs_mx": mx["speed"],
                    "vs_pairs": control["speed"],
                    "wins": sum(r > 1 for r in control["groups"]),
                    "min_vs_mx": min(mx["groups"]),
                }


def nodes(folder):
    for arm, _, rows in graphs(folder / "ztrace1.sqlite", "guards"):
        entries = defaultdict(list)
        for node, st, en, k, regs, blocks, threads, _, _ in rows:
            if "Derivativedirectionpaired" in k:
                family = "derivative"
            elif "DualGradient" in k:
                family = (
                    "situ_dy"
                    if "rotatedTrue" in k
                    else "qkv_dy"
                    if blocks == 3072
                    else "out_dy"
                )
            else:
                continue
            assert (arm == "guard_both") == (
                "GuardedDualGradient" in k or "CorrectedDerivative" in k
            )
            entries[family, node, regs, blocks, threads].append((en - st) / 1000)
        assert len(entries) == 24
        counts = defaultdict(int)
        for (family, _, regs, blocks, threads), times in entries.items():
            assert len(times) == 12
            counts[family] += 1
            yield {
                "arm": arm,
                "family": family,
                "block": 7 - counts[family],
                "regs": regs,
                "blocks": blocks,
                "threads": threads,
                "median_us": median(times),
                "mean_us": mean(times),
            }
        assert len(counts) == 4 and set(counts.values()) == {6}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    write(args.out / "updates.csv", list(timings(args.folder)))
    if args.profile:
        write(args.out / "nodes.csv", list(nodes(args.folder)))
