"""Audit checked replays and compare E128 evaluation policies at equal data."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import train_situ_packed_restart as task
from .report_nvfp4_tail import write
from .report_situ_h128_learning import LATE, T95, load, valid
from .report_situ_packed_decoder import timing

control = task.control
VIEWS = ("native", *task.VIEWS)


def audit_pair(d, mx):
    record = d["restart"]
    assert record["checked_steps"] == [100, 101, 108] and record["forced_repairs"] == 8
    assert (
        record["checkpoint_bytes"] > 1_000_000_000
        and record["equal_bytes_per_check"] > record["checkpoint_bytes"]
    )
    assert all(0 < record[k] < math.inf for k in ("save_s", "restore_s"))
    assert len(bytes.fromhex(record["sha256"])) == 32
    assert d["mx_history"] == mx["history"][:1800]
    assert d["mx_checks"] == [p["native"] for p in mx["fixed"][:18]]
    cursor = {"mx": 200, "delayed": 200}
    assert len(d["rows"]) == 32
    for g, s in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        for c, t in zip(s, d["rows"][8 * g : 8 * g + 8], strict=True):
            k = "mx" if (c == "A") != (d["opt"] == "muon") else "delayed"
            cursor[k] += 100
            assert (t["key"], t["group"], t["step"]) == (k, g, cursor[k])
            assert all(0 < t[clock] < math.inf for clock in ("gpu_ms", "wall_ms"))
    assert cursor == {"mx": 1800, "delayed": 1800}


def audit(d, opt, seed):
    assert (d["opt"], d["seed"]) == (opt, seed)
    assert same_sources(
        d["sources"],
        task.signatures(),
        "dc66deab0f6a17fb8bb866bd41ee963660ef240d341b2e1e30dc725f08bddbcc",
    )
    files = task.packed.paths(opt, seed)
    assert d["controls"] == {k: control.signature(p) for k, p in files.items()}
    mx = load(files["mx"])
    ref = load(files["delayed"])
    for k in ("init", "seed", "device", "data", "validation", "torch", "opt"):
        assert mx[k] == d[k] == ref[k]
    assert d["history"] == ref["history"][:3000] and not d["repairs"]
    assert d["native"] == [p["native"] for p in ref["fixed"]]
    if seed == 711:
        audit_pair(d, mx)
    else:
        assert (
            not d["rows"] and d["restart"] is d["mx_history"] is d["mx_checks"] is None
        )
    assert len(d["scores"]) == 5
    for row, step in zip(d["scores"], LATE, strict=True):
        assert row["step"] == step and row["native"] == d["native"][step // 100 - 1]
        assert set(row) == {"step", *VIEWS}
        assert all(valid(row[k]) for k in VIEWS)
        assert len({tuple(row[k]) for k in VIEWS}) == len(VIEWS)
    return mx


def summary(opt, ordered, margins, *, seeds=control.SEEDS, views=VIEWS):
    """Reduce paired observations per seed before applying the three-seed t bound."""
    assert len(set(seeds)) == len(seeds) == 3
    assert sorted((r["seed"], r["step"]) for r in ordered) == sorted(
        (seed, step) for seed in seeds for step in LATE
    )
    for name in views:
        for window in ("late", "end"):
            out = {"opt": opt, "view": name, "window": window}
            for field, factor in (("loss", 1), ("accuracy", 100)):

                def grouped(k, field=field, factor=factor, window=window):
                    return [
                        mean(
                            p[k + "_" + field] * factor
                            for p in ordered
                            if p["seed"] == seed
                            and (window == "late" or p["step"] == 3000)
                        )
                        for seed in seeds
                    ]

                values = grouped(name)
                ref = grouped("baseline")
                native = grouped("native")
                gap = [v - b for v, b in zip(values, ref, strict=True)]
                change = [v - n for v, n in zip(values, native, strict=True)]
                sign = 1 if field == "loss" else -1
                limit = margins[0] if field == "loss" else -100 * margins[1]
                out.update(
                    {
                        field: mean(values),
                        field + "_baseline": mean(ref),
                        field + "_vs_native": mean(change),
                        field + "_wins": sum(sign * x < 0 for x in change),
                        field + "_delta": mean(gap),
                        field + "_sd": stdev(gap),
                        field + "_bound": mean(gap)
                        + sign * T95 * stdev(gap) / math.sqrt(3)
                        if window == "end"
                        else "",
                        field + "_limit": limit if window == "end" else "",
                    }
                )
            out["pass"] = (
                out["loss_bound"] < out["loss_limit"]
                and out["accuracy_bound"] > out["accuracy_limit"]
                if window == "end"
                else ""
            )
            yield out


def report(folder, partial=False):
    scores = []
    groups = []
    rates = []
    times = []
    for opt in ("adamw", "muon"):
        refs = []
        ordered = []
        for seed in control.SEEDS:
            f = folder / f"{opt}{seed}.json"
            if partial and not f.is_file():
                continue
            d = load(f)
            mx = audit(d, opt, seed)
            refs.append(mx)
            if seed == 711:
                for clock in ("gpu_ms", "wall_ms"):
                    t = timing(d, clock, "mx")
                    rates.append(
                        {
                            **t,
                            "groups_above": sum(
                                t[f"group{i}"] >= 1.30 for i in range(1, 5)
                            ),
                        }
                    )
                    print(opt, clock, t["paired"], rates[-1]["groups_above"])
                times.append({"opt": opt, **d["restart"]})
            for obs in d["scores"]:
                i = obs["step"] // 100 - 1
                row = {"opt": opt, "seed": seed, "step": obs["step"]}
                for name in ("baseline", *VIEWS):
                    loss, acc = (
                        mx["fixed"][i]["native"] if name == "baseline" else obs[name]
                    )
                    row[name + "_loss"] = loss
                    row[name + "_accuracy"] = acc
                ordered.append(row)
        scores.extend(ordered)
        if len(refs) == 3:
            margins = control.frozen(refs)
            assert margins == load(control.ROOT / opt / "margins.json")
            aggregates = list(summary(opt, ordered, margins))
            groups.extend(aggregates)
    if scores:
        write(folder / "scores.csv", scores)
    if rates:
        write(folder / "timing.csv", rates)
        write(folder / "restart.csv", times)
    if len(scores) == 30:
        write(folder / "summary.csv", groups)
        for r in groups:
            print(
                r["opt"],
                r["view"],
                r["window"],
                round(r["loss"], 6),
                round(r["accuracy"], 4),
                r["pass"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=task.ROOT)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    report(a.folder, a.partial)
