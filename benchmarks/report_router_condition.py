"""Recheck learned logit conditioning against the archived matched E128 arm."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import write


def report(folder, stem="cond"):
    rows = []
    trajectory = []
    late = []
    for i in (0, 1):
        d = json.loads((folder / f"{stem}{i}.json").read_bytes())
        old = json.loads(
            (folder.parent / "learning" / f"learn128nv{i}.json").read_bytes()
        )
        keys = d["keys"]
        matched = keys == ["mx", "nv"]
        repeat = d["seed"] != 741
        assert d["recipe"] == old["recipe"]
        assert old["seed"] == 741 and old["reverse"] == bool(i)
        anchor = old
        if repeat:
            seed = d["seed"]
            assert seed in (742, 743) and d["steps"] == 3000
            assert matched or keys == ["base", "offset_one"]
            assert stem == (f"m{seed}" if matched else f"r{seed}")
            anchor = json.loads(
                (
                    folder.parents[2] / "masked_e128" / f"{old['opt']}{seed}.json"
                ).read_bytes()
            )
            assert d["task"]["mask_seed"] == 8000 + seed
            assert d["reverse"] == (bool(i) ^ (seed == 742))
            if matched:
                loss, acc = d["nv_weights_mx_readout"]
                assert isfinite(loss) and 0 <= acc <= 1
        else:
            assert d["reverse"] == old["reverse"]
        for field in ("seed", "device", "torch", "opt", "validation", "init"):
            assert d[field] == anchor[field]
        check_control = not (repeat and matched)
        if matched:
            old = json.loads((folder / f"biasone{i}.json").read_bytes())
            control, reference = "nv", "offset_one"
        elif repeat:
            old = json.loads((folder / f"m{seed}{i}.json").read_bytes())
            control, reference = "offset_one", "nv"
        else:
            control, reference = "base", "nv4"
        baseline = keys[0]
        for k in keys:
            recipe = d.get("recipes", {}).get(k, d["recipe"])
            assert recipe == {
                **old["recipe"],
                "steps": 1 if matched or k.endswith("_one") else 3,
            }
        steps = d.get("steps", 524)
        assert steps in (524, 3000)
        if check_control:
            assert d["init"] == old["init"]
            assert d["history"][control] == old["history"][reference][:steps]
        if steps == 3000:
            assert d["task"] == dict(old["task"], mask_seed=8000 + d["seed"])
            assert d["extra"] == old["extra"] and d["extra"]["targets"] == 630784
            if check_control:
                assert d["wide"][control] == old["wide"][reference]
            short = json.loads((folder / f"csoft{i}.json").read_bytes())
            for k in keys:
                if matched or k == "offset_one":
                    assert d["recipes"][k]["steps"] == 1
                elif not repeat:
                    assert d["history"][k][:524] == short["history"][k]
            assert [
                (s["key"], s["step"], s["count"])
                for s in d["late_rows"]
                if s["group"] == -1
            ] == [
                (k, 524 + 119 * turn, 119)
                for turn, offset in enumerate(range(0, 8, 2), start=1)
                for k in order(keys, 0, d["reverse"])[offset : offset + 2]
            ]
            timings = [r for r in d["late_rows"] if r["group"] >= 0]
            assert all(r["count"] == 125 for r in timings)
            assert [(r["key"], r["group"]) for r in timings] == [
                (k, g) for g in range(4) for k in order(keys, g, d["reverse"])
            ]
            for k in keys:
                samples = [s for s in timings if s["key"] == k]
                assert [r["step"] for r in samples] == list(range(1125, 3001, 125))
                loss, acc = d["wide"][k]
                assert isfinite(loss) and 0 <= acc <= 1
                p = paired(timings, baseline, k)
                if k != baseline:
                    assert p == d["late_speed"]
                late.append(
                    {
                        "opt": d["opt"],
                        "key": k,
                        "loss": loss,
                        "error_pct": 100 * (1 - acc),
                        "speed": p["speed"],
                        "wins": sum(g > 1 for g in p["groups"]),
                        "resident_bytes": d["setup"][k]["resident"],
                        "setup_peak_extra_bytes": d["setup"][k]["peak"],
                        **distribution([s["wall_ms"] for s in samples], "ms"),
                    }
                )
        assert [x["key"] for x in d["rows"]] == [
            k for g in range(4) for k in order(keys, g, d["reverse"])
        ]
        assert [s["step"] for s in d["checks"]] == [12, 140, 268, 396, 524] + (
            list(range(1000, 3001, 500)) if steps == 3000 else []
        )
        for j, (check, snap) in enumerate(zip(d["checks"], d["states"], strict=True)):
            if check_control:
                expected = old["checks"][j]
                assert check["step"] == expected["step"]
                assert check["scores"][control] == expected["scores"][reference]
            for key in keys:
                stats = snap[key]
                records = stats["records"]
                assert len(records) == len(stats["gains"]) == 4
                assert all(isfinite(v) for pair in stats["gains"] for v in pair)
                assert all(isfinite(v) for r in records for v in r.values())
                loss, acc = check["scores"][key]
                assert isfinite(loss) and 0 <= acc <= 1
                intervals = [
                    s
                    for s in d["rows"] + d.get("late_rows", [])
                    if s["key"] == key and s["step"] <= check["step"]
                ]
                assert sum(s.get("count", 32) for s in intervals) == check["step"] - 12
                seconds = (
                    sum(s.get("count", 32) * s["wall_ms"] for s in intervals) / 1000
                )
                trajectory.append(
                    {
                        "opt": d["opt"],
                        "key": key,
                        "step": check["step"],
                        "train_s_since_12": seconds,
                        "loss": loss,
                        "error_pct": 100 * (1 - acc),
                        "gain": mean(x[0] for x in stats["gains"]),
                        "bias": mean(x[1] for x in stats["gains"]),
                        **{m: mean(r[m] for r in records) for m in records[0]},
                    }
                )
        for k in keys:
            assert len(d["history"][k]) == steps and all(
                isfinite(v) for row in d["history"][k] for v in row
            )
            timing = [r for r in d["rows"] if r["key"] == k]
            assert [r["step"] for r in timing] == list(range(44, 525, 32))
            p = paired(d["rows"], baseline, k)
            if k != baseline:
                assert p == d["pairs"][baseline + "_to_" + k]
            snaps = [
                s
                for s in trajectory
                if s["opt"] == d["opt"] and s["key"] == k and s["step"] > 12
            ]
            rows.append(
                {
                    "opt": d["opt"],
                    "key": k,
                    "loss": snaps[-1]["loss"],
                    "error_pct": snaps[-1]["error_pct"],
                    "gain": snaps[-1]["gain"],
                    "bias": snaps[-1]["bias"],
                    **{
                        m: mean(s[m] for s in snaps)
                        for m in ("rounds", "surplus", "mass", "gap", "row_error")
                    },
                    **distribution([s["wall_ms"] for s in timing], "ms"),
                    "speed": p["speed"],
                    "wins": sum(g > 1 for g in p["groups"]),
                    **{
                        name: median(s["phase_ms"][j] for s in timing)
                        for j, name in enumerate(("fwd", "bwd", "optimizer"))
                    },
                }
            )
    if late:
        write(folder / f"{stem}_late.csv", late)
    write(folder / f"{stem}_summary.csv", rows)
    write(folder / f"{stem}_trajectory.csv", trajectory)
    return rows, late, trajectory


def show(rows):
    for r in rows:
        print(
            r["opt"],
            r["key"],
            *(
                round(r[k], 5)
                for k in (
                    "loss",
                    "error_pct",
                    "gain",
                    "rounds",
                    "surplus",
                    "mass",
                    "speed",
                    "wins",
                    "fwd",
                    "bwd",
                )
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--stem", default="cond")
    a = p.parse_args()
    show(report(a.folder, a.stem)[0])
