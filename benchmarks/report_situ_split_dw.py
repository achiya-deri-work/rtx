"""Verify and summarize split-K screens, held-out SiTU timings and E32 updates."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from .report_masked_updates import (
    CONTROL,
    ORDERS,
    distribution,
    ratio,
    summarize,
    write,
)

ROOT = Path("docs/nvfp4_goal/situ_sparsity/split_dw")
PHASES = ("forward", "backward", "joint")


def layers(screen, data, board):
    d = (512, 768)[board]
    assert screen["width"] == data["width"] == d
    assert screen["device"] == data["device"] and screen["torch"] == data["torch"]
    assert len(screen["rows"]) == 6
    assert [r["tokens"] for r in data["rows"]] == [32768, 8192, 16384]
    for r in data["rows"]:
        k = r["tokens"]
        stats = {"width": d, "tokens": k}
        for name, m, n in (("down", d, 512), ("gu", 1024, d)):
            (s,) = [t for t in screen["rows"] if t["shape"] == [m, n, k]]
            assert len(s["trials"]) == 15
            for t in s["trials"].values():
                assert (
                    t["relative"] < 0.005
                    and len(t["ms"]) == 8
                    and all(isfinite(x) and x > 0 for x in t["ms"])
                )
            t = {key: median(v["ms"]) for key, v in s["trials"].items()}
            winner = s["winner"]
            field = name + "_dw_tile"
            assert t[winner] == min(t.values())
            assert r["base"][field] == "64x64" and r["plan"][field] == winner
            stats[name] = winner
            stats[name + "_vs_best_unsplit"] = (
                min(v for p, v in t.items() if "_split" not in p) / t[winner]
            )
            stats[name + "_workspace_bytes"] = (
                4 * m * n * int(winner.split("_split")[1]) if "_split" in winner else 0
            )
        assert r["plan"] == dict(
            r["base"], down_dw_tile=stats["down"], gu_dw_tile=stats["gu"]
        )
        assert len(r["errors"]) == 3
        for y, dx, dgu, dd, rng in r["errors"]:
            assert y == dx == rng == 0 and max(dgu, dd) < 0.005
        stats["max_error"] = max(map(max, r["errors"]))
        assert len(r["groups"]) == 4
        for key in ("mx", "base", "trial"):
            assert len(r["oracle"][key]) == 4 and all(
                c > 0.85 and e < 0.6 for c, e in r["oracle"][key]
            )
            for idx, phase in enumerate(PHASES, 1):
                times = [row[idx] for g in r["groups"] for row in g if row[0] == key]
                assert median(times) == r["ms"][key][idx - 1]
                stats.update(distribution(times, key + "_" + phase))
        for key in ("mx", "base"):
            speeds = []
            for i, g in enumerate(r["groups"]):
                order = "".join(
                    "AB"[(row[0] == "trial") ^ bool(board)]
                    for row in g
                    if row[0] in (key, "trial")
                )
                assert order == ORDERS[i]

                def center(name, axis, group=g):
                    return median(x[axis] for x in group if x[0] == name)

                speeds.append([center(key, j) / center("trial", j) for j in (1, 2, 3)])
            assert speeds == r["ratios"][key][0]
            for i, phase in enumerate(PHASES):
                values = [s[i] for s in speeds]
                stats["vs_" + key + "_" + phase] = ratio(values)
                assert ratio(values) == r["ratios"][key][1][i]
                stats["min_vs_" + key + "_" + phase] = min(values)
        yield stats


def model(d, board):
    tokens = d["tokens"]
    assert tokens == 32768
    ref = json.loads(
        (CONTROL.parent / "stack" / str(tokens) / f"fast{board}.json").read_text()
    )
    assert all(
        d[k] == ref[k]
        for k in (
            "ref",
            "task",
            "data",
            "validation",
            "preparation",
            "chosen",
            "grouped",
        )
    )
    for key in ("mx_fast", "nv_fast"):
        assert d["history"][key] == ref["history"][key]
    assert d["counts"]["nv_fast"] == d["counts"]["nv_split"] == ref["counts"]["nv_fast"]
    assert d["split_plan"] == dict(
        d["chosen"], down_dw_tile="128x128_split8", gu_dw_tile="128x128_split4"
    )
    assert len(d["state_match"]) == len(d["checks"])
    return summarize(d, board, ("mx_fast", "nv_fast", "nv_split"))


if __name__ == "__main__":
    rows, stats, pairs = [], [], []
    for board in range(2):

        def load(name, idx=board):
            return json.loads((ROOT / f"{name}{idx}.json").read_text())

        rows.extend(layers(load("splitrun"), load("splitwhole"), board))
        timings, results = model(load("skstack32768_"), board)
        stats.extend(timings)
        pairs.extend(results)
    write(ROOT / "layers.csv", rows)
    write(ROOT / "updates.csv", stats)
    write(ROOT / "speed.csv", pairs)
