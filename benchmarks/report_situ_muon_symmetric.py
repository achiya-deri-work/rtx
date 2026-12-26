"""Validate symmetric Muon measurements and regenerate the E128 scorecard."""

import argparse
import math
from pathlib import Path
from statistics import median

from . import live_situ_mx_output as live
from .report_situ_shared_dx import phases

report = live.report
ROOT = live.ROOT / "muon"


def summarize(folder):
    old = report.load(live.ROOT / "both1.json")
    report.audit(old, "muon")
    profile = report.load(folder / "prof.json")
    gram = report.load(folder / "gram1.json")
    chunk = report.load(folder / "chunks1.json")
    dense = report.load(folder / "dense0.json")
    for row in (profile, gram, chunk):
        assert (row["device"], row["torch"]) == (old["device"], old["torch"])
    assert not any(dense["errors"].values())
    assert len(gram["rows"]) == 12
    assert all(not any(r["errors"].values()) for r in gram["rows"])
    assert len(chunk["results"]) == 8
    profiles = []
    for key in ("mx", "publish"):
        samples = profile["samples"][key]
        plain = [x["total"] for x in samples if not x["mode"]]
        traced = [x for x in samples if x["mode"]]
        assert len(plain) == len(traced) == 20
        profiles.append(
            {
                "arm": key,
                "plain_ms": median(plain),
                **{
                    k + "_ms": median(x[k] for x in traced)
                    for k in traced[0]
                    if k != "mode"
                },
            }
        )
    report.write(folder / "optimizer.csv", profiles)
    screens = []
    for name, values in [*chunk["results"].items(), ("dense", dense["ms"])]:
        base = median(values["base" if name == "dense" else "0"])
        for size, times in values.items():
            assert len(times) == 16 and all(0 < t < math.inf for t in times)
            screens.append(
                {
                    "bank": name,
                    "plan": size,
                    "ms": median(times),
                    "speedup": base / median(times),
                }
            )
    report.write(folder / "screen.csv", screens)
    same = report.load(folder / "same.json")
    assert (
        same["control"] == "separate" and same["gap_s"] == 4 and same["repeats"] == 32
    )
    assert (
        same["device"] == dense["device"]
        and same["torch"] == dense["torch"] == old["torch"]
    )
    assert same["orders"] == list(live.pair.job.ORDERS)
    assert same["opt"] == "muon" and same["seed"] == 711 and same["steps"] == 524
    assert same["counts"]["publish"] == same["counts"]["separate"]
    assert (
        same["counts"]["publish"]["shared_dx"]
        == same["counts"]["publish"]["shared_output"]
        == 4
    )
    assert (
        same["history"]["publish"]
        == same["history"]["separate"]
        == old["history"]["nv"][:524]
    )
    assert [c["step"] for c in same["checks"]] == [12, 140, 268, 396, 524]
    for c in same["checks"]:
        assert c["validation"]["separate"] == c["validation"]["publish"]
    assert len(same["groups"]) == 4
    for group, r in zip(same["groups"], same["ratios"], strict=True):
        assert all(
            len(t) == 4 and all(0 < v < math.inf for v in t) for t in group.values()
        )
        assert r == median(group["separate"]) / median(group["publish"])
    assert same["gain"] == 1 / median(1 / v for v in same["ratios"])
    report.write(
        folder / "steps.csv", [phases(same, k) for k in ("separate", "publish")]
    )
    doc = report.load(folder / "live.json")
    report.audit(doc, "muon")
    assert doc["fusion"] == live.signatures()
    assert all(
        doc[k] == old[k]
        for k in ("controls", "counts", "history", "seed", "vector", "lanes", "orders")
    )
    report.write(
        folder / "timing.csv",
        [report.by_clock(doc, key) for key in ("gpu_ms", "train_ms", "wall_ms")],
    )
    report.write(
        folder / "overhead.csv", [report.quality(doc, key) for key in ("mx", "nv")]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    summarize(p.parse_args().folder)
