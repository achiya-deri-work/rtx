"""Reconstruct the three clocks and verify archived H128 model trajectories."""

import argparse
from pathlib import Path
from statistics import median

from .compare_situ_seed_transfer import REFERENCES, ROLES, signature
from .report_nvfp4_tail import write
from .report_situ_hidden_panels import boundaries, load, quantile


def saved_bytes(ref):
    experts, rows, routes, d, hidden = ref["bank"]
    m = ref["tokens"]
    assert m * routes == experts * rows
    proj = 2 * 256 + m * (3 * d + d) // 8
    shared = m * (2 * d + 4 * 512) // 16
    routed = m * ((routes + 1) * d + 4 * routes * hidden) // 16
    return 4 * ref["depth"] * (proj + shared + routed)


def check(record, case, control):
    path = REFERENCES[case]
    ref = load(path)
    assert record["reference"] == signature(path)
    assert record["control"] == control and record["case"] == case
    for key in (
        "seed",
        "device",
        "torch",
        "opt",
        "depth",
        "tokens",
        "data",
        "init",
        "params",
        "validation",
        "orders",
        "steps",
        "gap_s",
        "repeats",
    ):
        assert record[key] == ref[key], key
    assert record["steps"] == 524 and record["repeats"] == 32
    assert len(record["groups"]) == 4 and len(record["checks"]) == 5
    assert record["counts"]["publish"]["bytes"] == saved_bytes(ref)
    for key in (control, "publish"):
        role = "mx" if key == "mx" else "publish"
        assert len(record["history"][key]) == 524
        assert record["history"][key] == ref["history"][role]
        assert all(
            record["counts"][key].get(r, 0) == ref["depth"] * (key == "publish")
            for r in ROLES
        )
        for new, old in zip(record["checks"], ref["checks"], strict=True):
            assert new["step"] == old["step"]
            assert new["validation"][key] == old["validation"][role]


def report(root):
    rows, clocks, ratios = [], [], []
    for case in REFERENCES:
        for suffix, control in (("nv", "materialized"), ("mx", "mx")):
            if case == "e128_32" and suffix == "nv":
                # Already qualified with both optimizers in the preceding study.
                continue
            r = load(root / f"{case}{suffix}.json")
            check(r, case, control)
            row = {
                "case": case,
                "tokens": r["tokens"],
                "control": control,
                "bytes_removed": r["counts"]["publish"]["bytes"],
            }
            fb = {}
            for key, label in ((control, "control"), ("publish", "inline")):
                times = [t for g in r["groups"] for t in g[key]]
                assert len(times) == 16 and min(times) > 0
                for p in (50, 95, 99):
                    row[f"{label}_p{p}_ms"] = quantile(times, p / 100)
                phases = r["phase_ms"][key]
                assert len(phases) == 16 and all(
                    len(t) == 3 and min(t) > 0 for t in phases
                )
                fb[key] = median(t[0] + t[1] for t in phases)
                for i, name in enumerate(("forward", "backward", "opt")):
                    row[f"{label}_{name}_ms"] = median(t[i] for t in phases)
                if control == "mx":
                    clocks.append(dict(case=case, **boundaries(r, key)))
            row["speed"] = row["control_p50_ms"] / row["inline_p50_ms"]
            row["fb_speed"] = fb[control] / fb["publish"]
            for i, g in enumerate(r["groups"], 1):
                assert len(g[control]) == len(g["publish"]) == 4
                row[f"group{i}"] = median(g[control]) / median(g["publish"])
            assert [row[f"group{i}"] for i in range(1, 5)] == r["ratios"]
            rows.append(row)
            print(case, control, row["speed"], row["fb_speed"])
            if control == "mx":
                a, b = clocks[-2:]
                ratios.append(
                    {
                        "case": case,
                        "tokens": r["tokens"],
                        "fb_speed": row["fb_speed"],
                        "graph_speed": a["graph_ms"] / b["graph_ms"],
                        "cuda_speed": a["block_ms"] / b["block_ms"],
                        "wall_speed": a["wall_ms"] / b["wall_ms"],
                        "inline_opt_percent": 100
                        * row["inline_opt_ms"]
                        / b["graph_ms"],
                        "inline_outside_percent": 100
                        * (b["wall_ms"] - b["graph_ms"])
                        / b["wall_ms"],
                        "min_group_speed": min(r["ratios"]),
                        "max_group_speed": max(r["ratios"]),
                    }
                )
                print(ratios[-1])
    write(root / "timing.csv", rows)
    write(root / "boundaries.csv", clocks)
    write(root / "ratios.csv", ratios)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
