"""Audit H128 preparation timings and the independently measured training pair."""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

from .probe_situ_h128_overlap import audit as audit_streams
from .report_nvfp4_tail import write
from .report_situ_h128_batch import output_rows
from .report_situ_h128_dx import ROOT, audit, load
from .report_trained_moe_prefill import paired
from .score_nvfp4_goal import quantile

SIZES = (4096, 8192, 16384, 32768)
MODES = ("peaks", "codes")


def prep(screen, ref):
    if screen["mode"] != "screen" or any(
        screen[k] != ref[k] for k in ("bank", "device", "torch")
    ):
        raise ValueError("Wrong screen")
    expected = set(product(SIZES, MODES))
    scores = {}
    results = []
    for raw in screen["timings"]:
        n, mode = raw["tokens"], raw["other"]
        if (n, mode) not in expected:
            raise ValueError("Unexpected preparation measurement")
        expected.remove((n, mode))
        t = paired(raw, ref["reverse"])
        speed = median(1 / g for g in raw["groups"])
        scores.setdefault(str(n), {})[mode] = speed
        results.append(
            {
                "experts": ref["experts"],
                "tokens": n,
                "mode": mode,
                "speed": speed,
                "min": 1 / t["max"],
                "max": 1 / t["min"],
                **{
                    f"{arm}_{key}_us": t[f"{name}_{key}"]
                    for name, arm in (("nv", "original"), ("other", "candidate"))
                    for key in ("p50", "p95", "p99")
                },
            }
        )
    if expected or scores != screen["speed"]:
        raise ValueError("Incomplete or inconsistent preparation measurements")
    large = scores["32768"]
    if screen["winner"] != max(large, key=large.get):
        raise ValueError("Wrong 32K winner")
    return results


def step(record, ref, mode):
    audit(record)
    if (
        record["control"] != "original"
        or record["mode"] != mode
        or any(
            record[k] != ref[k]
            for k in (
                "experts",
                "opt",
                "seed",
                "device",
                "torch",
                "depth",
                "bank",
                "params",
                "tokens",
                "steps",
                "data",
                "validation",
                "init",
                "orders",
                "reverse",
            )
        )
        or record["history"]["publish"] != ref["history"]["publish"]
        or any(
            a["validation"]["publish"] != b["validation"]["publish"]
            for a, b in zip(record["checks"], ref["checks"], strict=True)
        )
    ):
        raise ValueError("Training trajectory or controls changed")
    summary = {
        "experts": ref["experts"],
        "mode": mode,
        "speed": record["gain"],
        "min": min(record["ratios"]),
        "max": max(record["ratios"]),
    }
    for arm in ("original", "publish"):
        phases = record["phase_ms"][arm]
        if len(phases) != 16 or any(
            len(r) != 3 or not all(isfinite(t) and t > 0 for t in r) for r in phases
        ):
            raise ValueError("Invalid phase times")
        for label, values in zip(
            ("forward", "backward", "optimizer"), zip(*phases, strict=True), strict=True
        ):
            summary[f"{arm}_{label}_ms"] = median(values)
        summary[f"{arm}_ms"] = median(
            t for group in record["groups"] for t in group[arm]
        )
        summary[f"{arm}_peak_mib"] = record["setup"][arm]["peak_extra_bytes"] / 2**20
    return summary


def precision(record, ref, mode):
    """Audit complete precision runs against both archived trajectories."""
    audit(record)
    selected = ref["selected"]
    if ref["experts"] == 128:
        output_rows(ROOT.parent)
        selected = load(ROOT.parent / "oreview128.json")["selected"]
    if record["share_input"] != mode or record["selected"] != selected:
        raise ValueError("Changed shared plan or projection schedule")
    for key in ref.keys() - {
        "search_s",
        "phase_ms",
        "gain",
        "selected",
        "ratios",
        "resident_bytes",
        "groups",
        "setup",
    }:
        if record[key] != ref[key]:
            raise ValueError(f"Changed precision control {key}")
    row = {
        "experts": ref["experts"],
        "mode": mode,
        "paired": record["gain"],
        "min_group": min(record["ratios"]),
        "max_group": max(record["ratios"]),
    }
    for arm, label in (("mx", "mx"), ("publish", "nv")):
        times = [x for group in record["groups"] for x in group[arm]]
        for q in (50, 95, 99):
            row[f"{label}_p{q}_ms"] = quantile(times, q / 100)
        row[f"{label}_targets_s"] = round(record["tokens"] * 1000 / median(times))
        row[f"{label}_setup_s"] = record["setup"][arm]["seconds"]
        row[f"{label}_peak_mib"] = record["setup"][arm]["peak_extra_bytes"] / 2**20
        row[f"{label}_fb_ms"] = median(f + b for f, b, _ in record["phase_ms"][arm])
    row["speed"] = row["mx_p50_ms"] / row["nv_p50_ms"]
    row["joint"] = row["mx_fb_ms"] / row["nv_fb_ms"]
    row["remaining_ms"] = row["nv_p50_ms"] - row["mx_p50_ms"] / 1.30
    return row


def overlap(pilot, ref):
    if any(
        pilot[k] != ref[k]
        for k in (
            "bank",
            "tokens",
            "device",
            "torch",
            "reverse",
            "seed",
            "selected",
            "nv",
        )
    ):
        raise ValueError("Changed overlap control")
    for arm in ("mx", "publish"):
        data = pilot[arm]
        ratios = audit_streams(data, ref["reverse"])
        if data["gradients"] != 9 or ratios != data["ratios"]:
            raise ValueError("Incomplete overlap checks")
        for i, name in enumerate(("forward", "backward", "joint")):
            yield {
                "experts": ref["experts"],
                "arm": arm,
                "phase": name,
                "serial_ms": data["ms"]["serial"][i],
                "parallel_ms": data["ms"]["parallel"][i],
                "speed": median(s[i] for s in ratios),
                "min": min(s[i] for s in ratios),
                "max": max(s[i] for s in ratios),
            }


def intervals(record, samples):
    """Reconcile all replay events with the original enclosing batch timer."""
    n = record["repeats"]
    arms = {"mx": [], "publish": []}
    rows = iter(samples)
    for order, group in zip(record["orders"], record["groups"], strict=True):
        times = {arm: iter(g) for arm, g in group.items()}
        for label in order:
            key = {"A": "mx", "B": "publish"}[label]
            r = next(rows, None)
            if (
                not r
                or r["arm"] != key
                or r["step"] != 12 + n * (1 + len(arms[key]))
                or r["gpu"] != next(times[key])
                or len(r["graph"]) != n
                or len(r["gaps"]) != n - 1
                or not all(
                    isfinite(t) and t > 0 for t in [r["wall"], r["gpu"], *r["graph"]]
                )
                or not all(isfinite(t) and t >= 0 for t in r["gaps"])
                or sum(r["graph"]) + sum(r["gaps"]) > n * r["gpu"] + 0.001
            ):
                raise ValueError("Inconsistent replay timing")
            arms[key].append(r)
    if next(rows, None) is not None:
        raise ValueError("Extra timing block")
    for arm, batches in arms.items():
        per_graph = [sum(b["graph"]) / n for b in batches]
        gaps = [gap * 1000 for b in batches for gap in b["gaps"]]
        phase = record["phase_ms"][arm]
        yield {
            "arm": arm,
            "updates": len(batches) * n,
            "gaps": len(gaps),
            "wall_ms": median(b["wall"] for b in batches),
            "gpu_ms": median(b["gpu"] for b in batches),
            "graph_ms": median(per_graph),
            "outside_graph_us": 1000
            * median(b["gpu"] - t for b, t in zip(batches, per_graph, strict=True)),
            "gap_mean_us": sum(gaps) / len(gaps),
            **{f"gap_p{q}_us": quantile(gaps, q / 100) for q in (50, 95, 99)},
            "max_us": max(gaps),
            "fb_ms": median(f + b for f, b, _ in phase),
            "opt_ms": median(o for _, _, o in phase),
            "total_phase_ms": median(map(sum, phase)),
        }


def report(root, shards):
    measurements = []
    results = []
    comparisons = []
    pilots = []
    gaps = []
    for i in shards:
        path = root / f"run{i}"
        e = (128, 64)[i]
        ref = load(ROOT / f"hdxorder{e}.json")
        s = load(path / "screen.json")
        measurements.extend(prep(s, ref))
        if s["speed"]["32768"][s["winner"]] > 1:
            results.append(step(load(path / "step.json"), ref, s["winner"]))
            if (path / "precision.json").exists():
                comparisons.append(
                    precision(load(path / "precision.json"), ref, s["winner"])
                )
        if (path / "pilot.json").exists():
            pilots.extend(overlap(load(path / "pilot.json"), ref))
        if (path / "gaps").exists():
            instrumented = load(path / "gaps" / "precision.json")
            precision(instrumented, ref, s["winner"])
            gaps.extend(intervals(instrumented, load(path / "gaps" / "intervals.json")))
    write(root / "preparation.csv", measurements)
    if results:
        write(root / "updates.csv", results)
    if comparisons:
        write(root / "precision.csv", comparisons)
    if pilots:
        write(root / "overlap.csv", pilots)
    if gaps:
        write(root / "gaps.csv", gaps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--shards", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    a = p.parse_args()
    if len(set(a.shards)) != len(a.shards):
        p.error("Repeated GPU")
    report(a.root, a.shards)
