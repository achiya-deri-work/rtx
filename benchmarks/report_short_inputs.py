"""Audit rotating-window measurements of the short E128 prefill graphs."""

import argparse
from pathlib import Path
from statistics import median

from . import prefill_short_inputs as study
from .report_short_mixed import SIZES, load, paired, write


def check(doc, ref, i):
    assert doc["origin"] == ref["source"] and doc["windows"] == list(study.WINDOWS)
    for key in ("meta", "observations", "replays", "orders", "gap"):
        assert doc[key] == ref[key]
    assert len(doc["telemetry"]) == 2
    assert set(doc["hashes"]) == {str(n) for n in SIZES}
    for hashes in doc["hashes"].values():
        assert len(set(hashes["input"])) == len(hashes["input"]) == 64
        assert set(hashes["out"]) == set(study.NAMES)
        assert all(len(v) == 64 and len(set(v)) == 64 for v in hashes["out"].values())
    modes = set(study.NAMES) - {"mx"}
    opt = doc["meta"]["opt"]
    rows = []
    for t in doc["timings"]:
        n, g = map(int, t["tokens"].split("-"))
        mode = "nv" if t["other"] == "full_nv" else t["other"]
        rows.append(
            {"optimizer": opt, "tokens": n, "mode": mode, "cohort": g, **paired(t, i)}
        )
    assert len(rows) == len(SIZES) * len(modes) * 4
    assert {(r["tokens"], r["mode"], r["cohort"]) for r in rows} == {
        (n, m, g) for n in SIZES for m in modes for g in range(4)
    }
    summary = []
    for n in SIZES:
        for m in sorted(modes):
            group = [r for r in rows if r["tokens"] == n and r["mode"] == m]
            speeds = [r["speed"] for r in group]
            speed = median(speeds)
            wins = sum(r["wins"] for r in group)
            summary.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "mode": m,
                    "speed": speed,
                    "minimum": min(speeds),
                    "maximum": max(speeds),
                    "wins": wins,
                    "clear": wins == 16 and speed >= 1.02,
                    "candidate_us": median(r["candidate_p50"] for r in group),
                    "mx_us": median(r["control_p50"] for r in group),
                }
            )
    return rows, summary


def report(root):
    inputs = [load(root, f"inputs{i}") for i in (0, 1)]
    assert inputs[0]["source"] == inputs[1]["source"]
    for n in SIZES:
        assert (
            inputs[0]["hashes"][str(n)]["input"] == inputs[1]["hashes"][str(n)]["input"]
        )
    results = [check(doc, load(root, f"run{i}"), i) for i, doc in enumerate(inputs)]
    write(root / "groups.csv", results[0][0] + results[1][0])
    write(root / "inputs.csv", results[0][1] + results[1][1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
