"""Rebuild paired timing and phase statistics for saved O operands in E128."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

from .report_e32_stack import ORDERS, distribution, ratio
from .report_tuned_e128 import (
    FOLDER,
    OPTS,
    ROOT,
    check_bindings,
    check_selection,
    read,
    write,
)

ARMS = ("bf16", "columns", "seeded")


def summary(d, doc, opt, arms=ARMS):
    ref = read(ROOT / "depth8" / f"{opt}741.json")
    assert d["device"] == ref["device"] and d["opt"] == opt and d["seed"] == 741
    check_selection(d["selection"], doc["publication"]["selection"])
    assert [r["step"] for r in d["checks"]] == [12, 76, 140, 204, 268]
    assert all(r["scores"] == ref["history"]["B"][r["step"] - 1] for r in d["checks"])
    plans = doc["nv"]["out"]["phases"]
    packed = plans["columns"]["plan"]
    control = plans["matched"]["plan"]
    assert control == dict(packed, prepack=False, fwd=control["fwd"])
    assert set(d["history"]) == set(arms)
    assert len(d["rows"]) == 16 * len(arms)
    for row in d["rows"]:
        assert len(row["phase_ms"]) == 3
        assert all(
            0 < elapsed < float("inf")
            for elapsed in (row["wall_ms"], row["gpu_ms"], *row["phase_ms"])
        )
    for key in arms:
        assert d["history"][key] == ref["history"]["B"][:268]
        check_bindings(d["bindings"][key], doc, "nv")
        m = d["modes"][key]
        assert m["plan"] == (control if key == "bf16" else packed)
        assert m["base"].get("o", 0) == 8 * int(key == "bf16")
        assert m["extra"].get("projections", 0) == 8 * int(key == "seeded")
        size = 8 * (32768 * 768 // 8 + 256) * 4
        assert m["extra"].get("bytes", 0) == size * int(key == "seeded")
        assert m["base"]["bytes"] == doc["save"]["counts"]["bytes"] + size * int(
            key == "bf16"
        )
        assert all(
            m["base"][name] == 8 for name in ("routed", "shared", "shared_dx", "qkv")
        )
        assert d["setup"][key]["peak"] >= d["setup"][key]["resident"] > 0
    for a, b in combinations(arms, 2):
        paired = []
        for i, order in enumerate(ORDERS):
            rows = [t for t in d["rows"] if t["key"] in (a, b) and t["group"] == i]
            assert [t["key"] for t in rows] == [
                a if (letter == "A") ^ (opt == "muon") else b for letter in order
            ]
            x, y = [
                median(t["wall_ms"] for t in rows if t["key"] == key) for key in (a, b)
            ]
            paired.append(x / y)
        assert d["pairs"][a + "_to_" + b] == {"groups": paired, "speed": ratio(paired)}
    stats = []
    for k in arms:
        rows = [r for r in d["rows"] if r["key"] == k]
        assert [r["step"] for r in rows] == list(range(28, 269, 16))
        speed = d["pairs"].get("bf16_to_" + k, {"speed": 1.0, "groups": [1.0] * 4})
        stats.append(
            {
                "opt": opt,
                "comparison": "+".join(arms),
                "key": k,
                "speed": speed["speed"],
                "min_speed": min(speed["groups"]),
                "resident_mib": d["setup"][k]["resident"] / 2**20,
                **distribution([r["wall_ms"] for r in rows], "wall_ms"),
                **distribution([r["gpu_ms"] for r in rows], "gpu_ms"),
                **{
                    name: median(r["phase_ms"][j] for r in rows)
                    for j, name in enumerate(("f_ms", "b_ms", "opt_ms"))
                },
            }
        )
    return stats


def report(folder, inputs=None):
    results = []
    for i, opt in enumerate(OPTS):
        path = folder / f"{opt}.output.json"
        doc = read(folder / f"{opt}.search.json")
        if inputs:
            if (inputs[i] / "output.json").exists():
                d = read(inputs[i] / "output.json")
            else:
                d = {k: read(inputs[i] / f"output.{k}.json") for k in ARMS[1:]}
        else:
            d = read(path)
        if "pairs" in d:
            results.extend(summary(d, doc, opt))
            print(opt, d["pairs"])
        else:
            assert set(d) == set(ARMS[1:])
            for key in ARMS[1:]:
                results.extend(summary(d[key], doc, opt, ("bf16", key)))
                print(opt, d[key]["pairs"])
        if inputs:
            path.write_text(json.dumps(d, allow_nan=False) + "\n")
    write(folder / "output.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--inputs", type=Path, nargs=2)
    a = p.parse_args()
    report(a.folder, a.inputs)
