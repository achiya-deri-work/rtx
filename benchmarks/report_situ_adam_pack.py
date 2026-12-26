"""Audit H128 dual-layout optimizer observations and report paired speedups."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile


def audit(doc):
    assert doc["shape"] == [128, 256, 4, 768, 128]
    assert doc["optimizer"] in ("adamw", "muon") and doc["sweep_mib"] == 256
    muon = doc["optimizer"] == "muon"
    controls = {"separate", "mx", "dynamic", "square"}
    assert set(doc["pairs"]) == controls
    candidates = ("loop", "double", "full") if muon else ("staged", "fused")
    modes = controls | set(candidates)
    assert set(doc["screen_ms"]) == modes
    key = min(candidates, key=lambda k: median(t[3] for t in doc["screen_ms"][k]))
    assert key == doc["winner"]
    for k in modes:
        assert doc["counts"][k].get("routed", 0) == int(k != "mx")
        assert doc["counts"][k].get("input_first", 0) == int(muon and k != "mx")
        assert len(doc["checks"][k]) == 5
        assert all(0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in doc["checks"][k])
        assert len(doc["screen_ms"][k]) == 10


def rows(doc, device):
    audit(doc)
    key = doc["winner"]
    for base, groups in doc["pairs"].items():
        yield from pair_rows(device, base, key, groups, doc["optimizer"])


def pair_rows(device, base, key, groups, optimizer="adamw"):
    assert len(groups) == 4
    for g in groups:
        assert set(g) == {base, key}
        for times in g.values():
            assert len(times) == 4
            for t in times:
                assert len(t) == 4 and all(0 < v < math.inf for v in t)
                assert abs(sum(t[:3]) - t[3]) < 1e-5
    for j, phase in enumerate(("forward", "backward", optimizer, "total", "fwd_bwd")):

        def samples(group, arm, j=j):
            return [(t[j] if j < 4 else sum(t[:2])) * 1000 for t in group[arm]]

        ratios = [median(samples(g, base)) / median(samples(g, key)) for g in groups]
        threshold = 1.35 if base == "mx" and j < 2 else 1.0
        row = {
            "device": device,
            "control": base,
            "writer": key,
            "phase": phase,
            "paired": median(ratios),
            "threshold": threshold,
            "passing": sum(r >= threshold for r in ratios),
        }
        row.update({f"group{i + 1}": r for i, r in enumerate(ratios)})
        for name, k in (("base", base), ("writer", key)):
            vals = [v for g in groups for v in samples(g, k)]
            for p in (50, 95, 99):
                row[f"{name}_p{p}_us"] = quantile(vals, p / 100)
        yield row


def report(folder):
    docs = [json.loads((folder / f"pair{i}.json").read_text()) for i in range(2)]
    assert [d["reverse"] for d in docs] == [False, True]
    assert docs[0]["uuid"] != docs[1]["uuid"]
    for k in ("mx", "nv", "torch", "optimizer"):
        assert docs[0][k] == docs[1][k]
    out = [row for i, d in enumerate(docs) for row in rows(d, i)]
    write(folder / "timing.csv", out)
    for r in out:
        if r["phase"] == "total" or r["control"] in ("dynamic", "mx"):
            print(
                r["device"],
                r["control"],
                r["phase"],
                round(r["paired"], 5),
                r["passing"],
                round(r["base_p50_us"], 2),
                round(r["writer_p50_us"], 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
