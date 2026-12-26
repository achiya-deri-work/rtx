"""Audit the frozen block intervention on fresh D512 seeds."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median

from . import report_output_blocks as screen

parent = screen.parent
ROOT = screen.ROOT
SEEDS = (911, 912, 913)
ARMS = ("mx", "s16", "six", "subset")
LENGTHS = ((37,) * 4, (112, 112, 112, 111), (112, 112, 112, 111), (112, 112, 111, 111))


def check(d, opt, seed, mask, hashes, base):
    assert d["seed"] == seed and d["opt"] == opt and d["mode"] == "dx_first"
    assert d["mask"] == mask and d["screens"] == hashes
    assert all(d[k] == base[k] for k in ("torch", "device", "plans"))
    assert d["task"] == {**base["task"], "mask_seed": seed + 8000}
    hold = d["extra"]
    assert hold["targets"] == 315392 and hold["seed"] == 23911
    assert (
        hold["stop"] - hold["start"] == 256 * 8192
        and hold["start"] >= base["extra"]["stop"]
    )
    assert d["history"].keys() == d["final"].keys() == set(ARMS)
    assert d["handoff"].keys() == {"six", "subset"}
    assert d["setup"].keys() == {*ARMS, "six_start", "subset_start"}
    assert d["gc"] > 0 and all(t > 0 for t in d["handoff"].values())
    assert all(t["peak"] > 0 and t["seconds"] > 0 for t in d["setup"].values())
    assert d["final"]["mx"]["native"] == d["final"]["mx"]["common"]
    assert [r["step"] for r in d["checks"]] == [160, 607, 1054, 1500]
    for row in d["checks"]:
        parent.finite([row["scores"][k] for k in ARMS], 4)
    for k in ARMS:
        history = d["history"][k]
        parent.finite(history, 1500, 3)
        parent.finite([d["final"][k][s] for s in ("native", "common")], 2)
        if k != "mx":
            assert history[:12] == d["history"]["s16"][:12]
            assert history[12][:2] == d["history"]["s16"][12][:2]
            assert d["final"][k]["rng"] == d["final"]["s16"]["rng"]
    assert len({tuple(map(tuple, d["history"][k][12:160])) for k in ARMS}) == 4
    expected = (
        {
            k: sha256(json.dumps(d["history"][k][:160]).encode()).hexdigest()
            for k in ("subset", "six")
        }
        if seed == SEEDS[0]
        else {}
    )
    assert d["replay"] == expected
    assert len(d["rows"]) == 64
    reverse = bool((seed + int(opt == "muon")) % 2)
    position = dict.fromkeys(ARMS, 12)
    for group, counts in enumerate(LENGTHS):
        rows = d["rows"][16 * group : 16 * (group + 1)]
        assert [r["key"] for r in rows] == parent.order(ARMS, group, reverse)
        for k in ARMS:
            timings = [r for r in rows if r["key"] == k]
            assert tuple(r["count"] for r in timings) == counts
            for r in timings:
                position[k] += r["count"]
                assert r["step"] == position[k] and r["group"] == group
                assert len(r["phase_ms"]) == 3 and all(
                    isfinite(t) and t > 0
                    for t in (r["wall_ms"], r["gpu_ms"], *r["phase_ms"])
                )
    assert set(position.values()) == {1500}


def per_seed(d, k):
    r = parent.per_seed(d, k)
    r["blocks"] = screen.label(d["mask"]) if k == "subset" else k
    r["handoff_ms"] = 1000 * d["handoff"].get(k, 0)
    r["total_vs_mx_with_handoff"] = sum(
        row["wall_ms"] * row["count"] for row in d["rows"] if row["key"] == "mx"
    ) / (r["wall_ms_sum"] + r["handoff_ms"])
    r["prefix_setup_mib"] = d["setup"].get(k + "_start", {}).get("peak", 0) / 2**20
    r["loss_160"] = d["checks"][0]["scores"][k][0]
    r["accuracy_160"] = d["checks"][0]["scores"][k][1] * 100
    r["max_norm_13_160"] = max(t[2] for t in d["history"][k][12:160])
    for start, end in ((13, 160), (1451, 1500)):
        segment = d["history"][k][start - 1 : end]
        r[f"train_loss_{start}_{end}"] = mean(row[0] for row in segment)
        r[f"train_accuracy_{start}_{end}"] = 100 * mean(row[1] for row in segment)
    return r


def summarize(opt, k, groups, seeds):
    s = [row for row in seeds if row["optimizer"] == opt and row["arm"] == k]
    g = [row for row in groups if row["optimizer"] == opt and row["arm"] == k]
    assert len(s) == 3 and len(g) == 12
    result = {"optimizer": opt, "arm": k, "blocks": s[0]["blocks"]}
    for field in (
        "native_loss",
        "native_accuracy",
        "common_loss",
        "common_accuracy",
        "loss_160",
        "accuracy_160",
        "max_norm_13_160",
    ):
        result[field] = mean(row[field] for row in s)
    for field in ("native_loss", "common_loss"):
        result[field + "_wins_vs_nv"] = sum(row[field + "_vs_s16"] < 0 for row in s)
    result["median_total_vs_mx"] = median(row["total_vs_mx_with_handoff"] for row in s)
    for prefix, rows in (
        ("all", g),
        ("active", [row for row in g if row["group"] == 0]),
    ):
        result[prefix + "_wall"] = parent.ratio([r["wall_ms_vs_mx"] for r in rows])
        result[prefix + "_gpu"] = parent.ratio([r["gpu_ms_vs_mx"] for r in rows])
        result[prefix + "_min"] = min(
            min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) for r in rows
        )
        result[prefix + "_pass"] = sum(r["pass"] for r in rows)
    return result


def report(root=ROOT, out=ROOT):
    records, groups, seeds, windows, checks = [], [], [], [], []
    view = {"chosen": {}, "loss": {}}
    for opt in parent.ref.LOCKED:
        docs, hashes = screen.load(root, opt)
        mask = screen.select(screen.aggregate(docs))
        assert mask.bit_count() in (1, 2)
        view["chosen"][opt] = mask
        view["loss"][opt] = [
            [[v[0] for v in d["results"][str(m)]["scores"]] for m in screen.MASKS]
            for d in docs
        ]
        base, _, _ = parent.load_screen(parent.ROOT, opt, 751)
        for seed in SEEDS:
            d = json.loads((root / "confirm" / f"{opt}{seed}.json").read_bytes())
            check(d, opt, seed, mask, hashes, base)
            if records:
                assert (
                    d["extra"] == records[0]["extra"]
                    and d["source"] == records[0]["source"]
                )
            records.append(d)
            for k in ARMS:
                seeds.append(per_seed(d, k))
                for r in parent.grouped(d, k):
                    r["pass"] = int(min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) >= 1.25)
                    groups.append(r)
                for point in d["checks"]:
                    loss, acc = point["scores"][k]
                    checks.append(
                        {
                            "optimizer": opt,
                            "seed": seed,
                            "arm": k,
                            "step": point["step"],
                            "loss": loss,
                            "accuracy": 100 * acc,
                        }
                    )
            for r in d["rows"]:
                windows.append(
                    {
                        "optimizer": opt,
                        "seed": seed,
                        "arm": r["key"],
                        "group": r["group"],
                        "step": r["step"],
                        "count": r["count"],
                        "wall_ms": r["wall_ms"],
                        "gpu_ms": r["gpu_ms"],
                        "host_excess_ms": (r["wall_ms"] - r["gpu_ms"]) * r["count"],
                    }
                )
    for field in ("init", "data"):
        assert len({d[field] for d in records}) == 3
        for seed in SEEDS:
            assert len({d[field] for d in records if d["seed"] == seed}) == 1
    summary = [
        summarize(opt, k, groups, seeds) for opt in parent.ref.LOCKED for k in ARMS
    ]
    view["final"] = summary
    template = Path(__file__).with_name("output_blocks.html").read_text()
    assert template.count("__DATA__") == 1
    (out / "index.html").write_text(
        template.replace(
            "__DATA__", json.dumps(view, allow_nan=False, separators=(",", ":"))
        )
    )
    for name, rows in (
        ("summary", summary),
        ("seeds", seeds),
        ("groups", groups),
        ("windows", windows),
        ("checks", checks),
    ):
        parent.write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    report(a.root, a.root)
