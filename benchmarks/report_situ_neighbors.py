"""Audit all E128 precision pairs and isolate the extra forward scale choices."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from . import report_situ_h128_learning as metric
from .report_nvfp4_tail import write
from .report_situ_h128_pool import CORPUS, crossing, stream_hash, sustained
from .report_situ_panels import late_pairs
from .train_situ_neighbors import REFERENCE, ROOT, study

RECIPES = ("mx", "nv", "neighbors")


def probe_summary(data):
    timing = data["times_us"]
    assert len(data["errors"]) == 3
    for name in ("base", "adjacent"):
        times = timing[name]
        assert len(times) == 16 and min(times) > 0
        row = {"mode": name, "median_us": median(times)}
        for key in ("qkv", "o"):
            for i, k in enumerate(("error", "aligned_gain")):
                row[key + "_" + k] = mean(r[name][key][i] for r in data["errors"])
        yield row


def checked(path, opt, seed, recipe):
    d = study.load(path)
    old = study.load(study.STUDY / opt / f"mx{seed}.json")
    assert d["independent_norms"] is True and d["recipe"] == recipe
    assert d["reference"] == study.signature(REFERENCE)
    for k in (
        "device",
        "torch",
        "init",
        "data",
        "validation",
        "tokens",
        "params",
        "zero",
    ):
        assert d[k] == old[k], k
    if recipe == "neighbors":
        calls = d["compiled_neighbors"]
        assert calls["qkv"] == calls["o"] >= 4
    ref = study.load(REFERENCE) if opt == "muon" else old
    metric.audit(
        d,
        128,
        opt,
        seed,
        "mx" if recipe == "mx" else "publish",
        study=ROOT,
        pool=ref,
        changed_forward=recipe == "neighbors",
    )
    for key, n in [("data", metric.END), ("validation", 0), ("consumed", d["step"])]:
        assert d[key] == stream_hash(CORPUS, seed, n), key
    return d


def effects(base, candidate):
    """Contrast late paired deltas against the same MX run for each seed."""
    assert len(base) == len(candidate) == 2
    for a, b in zip(base, candidate, strict=True):
        assert (a["seed"], a["opt"], a["basis"]) == (b["seed"], b["opt"], b["basis"])
        out = {k: a[k] for k in ("opt", "seed", "basis")}
        for key in ("native_loss", "native_accuracy", "bf16_loss", "bf16_accuracy"):
            out[key] = b[key] - a[key]
        yield out


def combine(group):
    for basis in ("data", "time"):
        pairs = [r for r in group if r["basis"] == basis]
        assert tuple(r["seed"] for r in pairs) == metric.SEEDS
        assert len({r["opt"] for r in pairs}) == 1
        result = {"opt": pairs[0]["opt"], "basis": basis}
        for key in ("native_loss", "native_accuracy", "bf16_loss", "bf16_accuracy"):
            values = [r[key] for r in pairs]
            result[key] = mean(values)
            result[key + "_sd"] = stdev(values)
            result[key + "_wins"] = sum(
                v < 0 if key.endswith("loss") else v > 0 for v in values
            )
        result["both_losses_nonincreasing"] = (
            max(result["native_loss"], result["bf16_loss"]) <= 0
        )
        yield result


def report(folder, partial):
    tables = defaultdict(list)
    if (folder / "probe.json").exists():
        tables["probe"].extend(probe_summary(study.load(folder / "probe.json")))
    for opt in ("muon", "adamw"):
        root = folder / opt
        pair = folder / f"paired_{opt}.json"
        if pair.is_file():
            from . import compare_situ_neighbors as timing

            record = study.load(pair)
            assert record["opt"] == opt
            timing.verify(
                record,
                {k: study.load(root / f"{k}711.json") for _, k in timing.ARMS},
            )
            tables["paired"].append(timing.summary(record))
        controls = []
        groups = defaultdict(list)
        paired = []
        for seed in metric.SEEDS:
            live = {}
            late = {}
            for recipe in RECIPES:
                path = root / f"{recipe}{seed}.json"
                if partial and not path.exists():
                    continue
                record = checked(path, opt, seed, recipe)
                live[recipe] = record
                row = metric.performance(record)
                row["recipe"] = recipe
                if recipe == "neighbors":
                    assert live["nv"]["history"][0] != record["history"][0]
                    row["repeat_history"] = ""
                else:
                    prior = (
                        study.STUDY / opt / f"mx{seed}.json"
                        if recipe == "mx"
                        else study.EARLIER / opt / f"bf16_fp32_{seed}.json"
                    )
                    row["repeat_history"] = (
                        study.load(prior)["history"][: metric.END]
                        == record["history"][: metric.END]
                    )
                tables["performance"].append(row)
                if recipe == "mx":
                    controls.append(record)
                    continue
                control = live["mx"]
                metric.match(control, record)
                step = sustained(control, record)
                tables["sustained"].append(dict(step, recipe=recipe))
                points = list(metric.points(control, record))
                groups[recipe].extend(points)
                late[recipe] = list(late_pairs(points))
                for k, v in (
                    ("points", points),
                    ("late", late[recipe]),
                    ("crossings", [crossing(points, m) for m in ("native", "bf16")]),
                ):
                    tables[k].extend(dict(r, recipe=recipe) for r in v)
                print(
                    opt,
                    recipe,
                    seed,
                    round(step["speed"], 4),
                    *[round(r["native_loss"], 6) for r in late[recipe]],
                )
            if "neighbors" in live:
                paired.extend(effects(late["nv"], late["neighbors"]))
        if len(controls) == 3:
            margins = study.frozen(controls)
            assert study.load(root / "margins.json") == margins
            for recipe, points in groups.items():
                if len({r["seed"] for r in points}) == 3:
                    tables["summary"].extend(
                        dict(r, recipe=recipe)
                        for r in metric.comparisons(points, margins)
                    )
                    tables["sensitivity"].extend(
                        dict(r, recipe=recipe) for r in metric.sensitivity(points)
                    )
        tables["effects"].extend(paired)
        if len(paired) == 6:
            tables["change"].extend(combine(paired))
    if not partial:
        assert len(tables["performance"]) == 18 and len(tables["change"]) == 4
    for name, rows in tables.items():
        if rows:
            write(folder / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.out, args.partial)
