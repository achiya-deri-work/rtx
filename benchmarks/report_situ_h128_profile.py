"""Check E128 projection choices, phase timings and matched decoder trajectories."""

import argparse
import csv
from pathlib import Path
from statistics import median

from .compare_situ_h128_scale import projections
from .report_nvfp4_tail import write
from .report_situ_h128_front import phase_rows
from .report_situ_h128_scale import (
    CONTROL,
    ROOT,
    check_match,
    hashes,
    load,
    summary,
    verify,
)
from .report_trained_moe_prefill import paired


def report(root):
    ref = load(CONTROL)
    baseline = load(CONTROL.parents[1] / "scale/long.json")
    gpu = load(ROOT / "hdxorder64.json")["device"]
    pairs = []
    for size, source in [(32, ref), (64, baseline)]:
        result = load(root / f"layers{size}.json")
        if result["device"] != gpu or result["model_device"] != source["device"]:
            raise ValueError("Expected independent component measurements")
        for key in ("tokens", "bank", "torch", "selected", "nv", "mx_variant"):
            if result[key] != source[key]:
                raise ValueError(key)
        for role in ("routed", "shared", "qkv", "out"):
            pairs.extend(
                dict(tokens=source["tokens"], screen="original", **row)
                for row in phase_rows(128, role, result[role])
            )
        with (root / f"s{size}.csv").open() as f:
            trace = list(csv.DictReader(f))
        assert {r["label"] for r in trace} == {
            "situ_E128_mx_muon",
            "situ_E128_publish_muon",
        }
        assert all(int(r["steps"]) == 12 and float(r["sum_us"]) >= 0 for r in trace)

    settings = projections(root, ref)
    for role, filename in (("out", "output"), ("qkv", "qkv")):
        candidate = load(root / f"{filename}.json")
        assert candidate["device"] == gpu and candidate["tokens"] == 65536
        assert all(len(candidate["screen"][k]) == n for k, n in (("mx", 4), ("nv", 5)))
        pairs.extend(
            dict(tokens=65536, screen="retuned", **row)
            for row in phase_rows(128, role, candidate[role])
        )

    new = load(root / "winner.json")
    data = hashes(65536)
    verify("long", baseline, ref, ref["device"], data)
    verify("long", new, dict(ref, selected=settings), ref["device"], data)
    check_match(new, baseline)
    shallow = load(CONTROL.parents[1] / "scale/shallow.json")
    verify("shallow", shallow, ref, gpu, hashes(32768))
    scores = []
    for case, original, filename in (
        ("shallow", shallow, "fused32"),
        ("long", new, "fused"),
    ):
        fused = load(root / f"{filename}.json")
        if not fused.get("wide_repair") or original.get("wide_repair"):
            raise ValueError("Changed early repair setting")
        verify(
            case,
            fused,
            dict(ref, selected=original["selected"]),
            original["device"],
            (original["data"], original["validation"]),
        )
        check_match(fused, original)
        if case == "long":
            scores.append(dict(summary(case, baseline), case="original"))
        scores.append(
            dict(
                summary(case, original),
                case="retuned" if case == "long" else "original",
            )
        )
        scores.append(dict(summary(case, fused), case="fused"))
    repair = load(root / "repair.json")
    assert repair["device"] == gpu and repair["torch"] == ref["torch"]
    assignment = [paired(row, False) for row in repair["timings"]]
    assert [r["tokens"] for r in assignment] == [32768, 65536]
    movement = load(root / "movement.json")
    assert movement["bank"] == baseline["bank"] and movement["device"] == ref["device"]
    for k, count in (("combine", 12), ("dx", 36)):
        assert len(movement[k]) == count
        assert all(
            len(r["us"]) == 8 and median(r["us"]) == r["median_us"] for r in movement[k]
        )
    write(root / "directions.csv", pairs)
    write(root / "steps.csv", scores)
    write(root / "assignment.csv", assignment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
