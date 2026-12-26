"""Check D512 projection evidence and extract per-call median and tail timings."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .report_e32_stack import distribution
from .report_e32_traces import write

ROOT = Path("docs/nvfp4_goal/projection_direct/transfer/pipeline/registers")


def audit(arm, record, reverse):
    groups = record["groups"]
    order = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
    assert len(groups) == 4
    for expected, observed in zip(order, groups, strict=True):
        assert [x[0] for x in observed] == [
            "mx" if (v == "A") ^ reverse else "nv" for v in expected
        ]
    for i, key in enumerate(("fwd", "bwd", "joint"), 1):
        ratios = [
            median(r[i] for r in g if r[0] == "mx")
            / median(r[i] for r in g if r[0] == "nv")
            for g in groups
        ]
        assert ratios == [r[i - 1] for r in record["ratios"]]
        assert (
            1 / median(1 / r for r in ratios)
            == record.get("speed", record.get("speedup"))[i - 1]
        )
        scale = 1000 / arm["calls"] if "ms" in record else 1
        for mode in ("mx", "nv"):
            times = [r[i] * scale for g in groups for r in g if r[0] == mode]
            role = "base" if mode == "mx" else "candidate"
            arm.update(distribution(times, role + "_" + key + "_us"))
        arm[key + "_speed"] = 1 / median(1 / r for r in ratios)
        target = 1.35 if key == "fwd" else 1.2 if key == "bwd" else 1
        arm[key + "_passes"] = sum(r >= target for r in ratios)
    return arm


def summarize(root, board):
    def load(stem):
        return json.loads((root / f"oreg{stem}{board}.json").read_bytes())

    timing = load("replay")
    trace = load("trace")
    depth = load("depth")
    assert timing["reverse"] == depth["reverse"] == bool(board)
    assert timing["device"] == trace["device"] == depth["uuid"]
    assert timing["cases"] == trace["cases"] == depth["cases"]
    assert timing["seeds"] == [711, 712, 713, 714]
    assert timing["replays"] == 12 and timing["gap"] == 4
    assert set(timing["pairs"]) == {"fresh", "vec4", "vec8", "paired_scale"}
    assert len(trace["order"]) == 5
    assert {k for _, k in trace["order"]} == set(timing["pairs"]) | {"mx"}
    assert all(
        timing["scores"][k][0] == timing["scores"]["fresh"][0] for k in timing["cases"]
    )
    for tag, n in [("a", 24), ("near", 72), ("store", 108), ("ld", 96)]:
        doc = load(tag)
        assert doc["device"] == timing["device"] and doc["copies"] == 8
        results = doc["us"]
        assert len(results) == n + 2 and all(len(v) == 24 for v in results.values())
        print(
            board,
            tag,
            min((median(v), k) for k, v in results.items() if len(k.split("_")) != 8),
        )
    with (root / f"trace{board}.csv").open() as f:
        rows = list(csv.DictReader(f))
    for _, name in trace["order"]:
        data = [r for r in rows if r["arm"] == name]
        assert len(data) == 64
        assert all(
            int(r["span_ns"])
            == sum(int(r[k]) for k in ("pack_ns", "gap_ns", "gemm_ns"))
            for r in data
        )
        assert all(int(r["gemm_dynamic_bytes"]) == 0 for r in data) == (
            name in timing["cases"]
        )
    for name, record in timing["pairs"].items():
        yield audit(
            {
                "gpu": board,
                "study": "replay",
                "calls": 1,
                "base": "mx",
                "candidate": name,
            },
            record,
            bool(board),
        )
    for study in ("depth", "control"):
        rerun = load(study)
        assert rerun["uuid"] == timing["device"] and rerun["cases"] == timing["cases"]
        assert rerun["reverse"] == bool(board)
        assert set(rerun["results"]) == {"1", "8"}
        for count, comparisons in rerun["results"].items():
            assert set(comparisons) == (
                {"mx", "serial", "mx_control"}
                if study == "control"
                else {"mx", "serial"}
            )
            for base, record in comparisons.items():
                assert record["replays_per_sample"] == 12
                yield audit(
                    {
                        "gpu": board,
                        "study": study,
                        "calls": int(count),
                        "base": "mx"
                        if base == "mx_control"
                        else rerun["mapping"][base],
                        "candidate": "fresh"
                        if base == "mx_control"
                        else "paired_scale",
                    },
                    record,
                    bool(board),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    rows = [r for board in (0, 1) for r in summarize(args.root, board)]
    for r in rows:
        print(
            *(r[k] for k in ("gpu", "study", "calls", "base", "candidate")),
            *(
                round(r[k], 4)
                for k in ("fwd_speed", "bwd_speed", "joint_speed", "fwd_passes")
            ),
        )
    write(args.root / "timing.csv", rows)
