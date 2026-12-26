"""Verify paired E128 quota replays and attribute captured repair costs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import clean, graphs, write
from .report_masked_e128 import ROOT
from .report_masked_profile import interval


def update(path, board, control):
    doc = json.loads(path.read_bytes())
    opt = ("adamw", "muon")[board]
    ref = json.loads((ROOT / f"{opt}741.json").read_bytes())
    assert doc["opt"] == opt and doc["seed"] == 741
    assert all(ref[k] == doc[k] for k in ("init", "torch", "device"))
    keys = [control, "mx_bins", "nv_bins"]
    rows = doc["rows"]
    assert [r["key"] for r in rows] == [
        k for g in range(4) for k in order(keys, g, doc["reverse"])
    ]
    assert [r["step"] for r in doc["checks"]] == [12, 140, 268, 396, 524]
    for k in keys:
        assert doc["uses"][k] >= 4
        arm = "A" if k.startswith("mx") else "B"
        assert doc["history"][k] == ref["history"][arm][:524]
        assert [r["step"] for r in rows if r["key"] == k] == list(range(44, 525, 32))
    for r in doc["checks"]:
        assert r["scores"][control] == r["scores"][control + "_bins"]
    for a, b in ((control, control + "_bins"), ("mx_bins", "nv_bins")):
        result = paired(rows, a, b)
        assert result == doc["pairs"][a + "_to_" + b]
        row = {
            "file": path.name,
            "optimizer": opt,
            "baseline": a,
            "candidate": b,
            "stride": doc["stride"],
            "speed": result["speed"],
            "wins": sum(x > 1 for x in result["groups"]),
            "min_speed": min(result["groups"]),
        }
        for label, k in (("before", a), ("after", b)):
            samples = [r for r in rows if r["key"] == k]
            row.update(distribution([r["wall_ms"] for r in samples], label + "_ms"))
            for i, phase in enumerate(("forward", "backward", "optimizer")):
                row[label + "_" + phase] = median(r["phase_ms"][i] for r in samples)
            row[label + "_mib"] = doc["setup"][k]["peak"] / 2**20
        yield row


def trace(raw, stem, layers):
    for board in (0, 1):
        for arm, _, rows in graphs(raw / (stem + str(board) + ".sqlite"), "expert"):
            calls = defaultdict(list)
            for row in rows:
                calls[row[-1]].append(row)
            assert len(calls) == 12
            for step, call in enumerate(calls.values(), 13):
                names = [clean(x[3]) for x in call]
                times, _ = interval(call)
                prices = [
                    i for i, n in enumerate(names) if n.endswith("WarpQuantileKernel")
                ]
                assert len(prices) == 5 * layers
                checks = [
                    i for i, n in enumerate(names) if n.endswith("ConditionKernel")
                ]
                rounds = len(checks) - layers * 2
                scope = set()
                elapsed = 0
                for start, stop in zip(
                    prices[::5], prices[5::5] + [len(call)], strict=True
                ):
                    layer = [i for i in checks if start < i < stop]
                    scope.update(range(layer[0], layer[-1] + 1))
                    elapsed += call[layer[-1]][2] - call[layer[0]][1]
                selectors = [i for i in scope if "CachedQuotaSelect" in names[i]]
                quota = [i for i in scope if "QuotaKernel" in names[i]]
                assert len(selectors) == 2 * rounds
                assert len(quota) in (3 * rounds, 8 * rounds)
                yield {
                    "trace": stem,
                    "board": board,
                    "arm": arm,
                    "step": step,
                    "rounds": rounds,
                    "quota_launches": len(quota) + len(selectors),
                    "span_us": elapsed / 1e3,
                    "select_us": sum(times[i] for i in selectors) / 1e3,
                    "other_quota_us": sum(times[i] for i in quota) / 1e3,
                    "active_us": sum(times[i] for i in scope) / 1e3,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--raw", type=Path)
    a = p.parse_args()
    if a.raw:
        data = [
            r
            for stem, layers in (("dyprofile", 6), ("widephase", 4))
            for r in trace(a.raw, stem, layers)
        ]
        write(a.folder / "repair.csv", data)
    rows = []
    for ctrl, stem in (("nv", "binos"), ("mx", "binmx")):
        for b in (0, 1):
            if (path := a.folder / f"{stem}{b}.json").is_file():
                rows.extend(update(path, b, ctrl))
    if rows:
        write(a.folder / "updates.csv", rows)
