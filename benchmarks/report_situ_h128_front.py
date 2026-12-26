"""Audit H128 paired training and summarize the complete step and phase costs."""

import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from . import report_situ_h128_learning as learning
from .score_nvfp4_goal import quantile

ROOT = Path("docs/nvfp4_goal/published_grid/model/front")
KEYS = ("mx", "publish", "mx_new", "publish_new")


def select(screen):
    """Retain the current plan unless an exact candidate saves at least 1.5%."""
    winners = {}
    for role in ("qkv", "out", "shared"):
        for mode in ("mx", "nv"):
            key = role + mode
            rows = screen[key]
            assert len(rows) == (3 if key == "sharedmx" else 7)
            assert all(
                len(r["ms"]) == 10 and all(0 < t < math.inf for t in r["ms"])
                for r in rows
            )
            assert all(
                len(r["err"]) == (4 if role == "shared" else 3)
                and all(0 <= v < math.inf for v in r["err"])
                for r in rows
            )
            assert all(v == 0 for v in rows[0]["err"])
            best = min(
                (r for r in rows if not any(r["err"])), key=lambda r: median(r["ms"])
            )
            winners[key] = (
                best if median(best["ms"]) <= 0.985 * median(rows[0]["ms"]) else rows[0]
            )["p"]
    return winners


def audit(run, ref, prior=None):
    for field in (
        "data",
        "init",
        "seed",
        "validation",
        "device",
        "experts",
        "torch",
        "router",
        "schedule",
        "tokens",
        "reverse",
        "opt",
        "depth",
        "steps",
        "params",
    ):
        assert run[field] == ref[field], field
    assert run["steps"] == 524 and run["opt"] == "muon"
    assert run["front"] in ("ordered", "both", "paired", "ordered_fp32")
    exact = run["front"] == "ordered_fp32"
    keys = KEYS
    if exact:
        assert prior is None and run["state_checks"] == [12, 140, 268, 396, 524]
        keys = KEYS[:2] + ("mx_ordered", "publish_ordered") + KEYS[2:]
    assert set(run["arms"]) == set(keys)
    assert len(run["orders"]) == 4
    for order, reverse in zip(run["orders"], (0, 1, 1, 0), strict=True):
        assert len(order) == 4 * len(keys)
        for a, b in combinations(keys, 2):
            labels = "".join("A" if k == a else "B" for k in order if k in (a, b))
            assert labels == ("BAABABBA" if reverse ^ run["reverse"] else "ABBABAAB")
    for k, r in run["arms"].items():
        assert len(r["ms"]) == 4 and all(len(g) == 4 for g in r["ms"])
        assert len(r["phase"]) == 16 and all(len(v) == 3 for v in r["phase"])
        assert all(math.isfinite(t) and t > 0 for g in r["ms"] + r["phase"] for t in g)
        assert len(r["history"]) == 524
        assert all(
            loss > 0 and 0 <= acc <= 1 and grad > 0 and math.isfinite(loss + grad)
            for loss, acc, grad in r["history"]
        )
        assert [p[0] for p in r["checks"]] == [12, 140, 268, 396, 524]
        assert all(0 < l < math.inf and 0 <= a <= 1 for _, l, a in r["checks"])
        if prior is not None:
            previous = prior["arms"][k.split("_")[0] + "_new"]
            for name in ("checks", "history"):
                assert r[name] == previous[name]
        elif exact or k in ("mx", "publish") or run["front"] == "ordered":
            side = k.split("_")[0]
            assert r["history"] == ref["history"][side]
            assert r["checks"] == [
                [c["step"], *c["validation"][side]] for c in ref["checks"]
            ]


def tables(root=ROOT, refs=ROOT.parent / "muon", tuned=False, exact=False):
    assert not (exact and tuned)
    costs, ratios = [], []
    for e in (64, 128):
        ref = json.loads((refs / f"hmuon{e}mx.json").read_text())
        path = (
            root / "exact" / f"hexact{e}f32.json"
            if exact
            else root / f"hfront{e}both.json"
        )
        d = json.loads(path.read_text())
        audit(d, ref)
        assert d["front"] == ("ordered_fp32" if exact else "both") and d["experts"] == e
        if exact:
            assert d["selected"] == select(
                json.loads((root / f"hopt{e}.json").read_text())
            )
        if tuned:
            prior = d
            d = json.loads((root / f"hfront{e}tuned.json").read_text())
            assert d["front"] == "both"
            screen = json.loads((root / f"hopt{e}.json").read_text())
            assert d["selected"] == select(screen)
            audit(d, ref, prior)
        for k, r in d["arms"].items():
            times = [v for g in r["ms"] for v in g]
            f, b, u = map(median, zip(*r["phase"], strict=True))
            costs.append(
                {
                    "experts": e,
                    "arm": k,
                    "p50": median(times),
                    "p95": quantile(times, 0.95),
                    "p99": quantile(times, 0.99),
                    "targets_s": round(d["tokens"] * 1000 / median(times)),
                    "fwd": f,
                    "bwd": b,
                    "clip_update": u,
                    "resident_mib": r["resident_bytes"] / 2**20,
                    "setup_s": r["setup_s"],
                    "val_loss": r["checks"][-1][1],
                    "val_accuracy": r["checks"][-1][2],
                }
            )
        pairs = [
            ("mx", "publish"),
            ("mx_new", "publish_new"),
            ("mx", "mx_new"),
            ("publish", "publish_new"),
        ]
        if exact:
            pairs.append(("mx_ordered", "publish_ordered"))
            for name in ("mx", "publish"):
                pairs.append((name, name + "_ordered"))
                pairs.append((name + "_ordered", name + "_new"))
        for a, b in pairs:
            x, y = (d["arms"][name] for name in (a, b))
            ratios_by_group = [
                median(p) / median(q) for p, q in zip(x["ms"], y["ms"], strict=True)
            ]
            phase = [
                list(map(median, zip(*arm["phase"], strict=True))) for arm in (x, y)
            ]
            ratios.append(
                {
                    "experts": e,
                    "control": a,
                    "candidate": b,
                    "gain": 1 / median([1 / r for r in ratios_by_group]),
                    "min_group": min(ratios_by_group),
                    "max_group": max(ratios_by_group),
                    "fwd_ratio": phase[0][0] / phase[1][0],
                    "bwd_ratio": phase[0][1] / phase[1][1],
                    "joint_ratio": sum(phase[0][:2]) / sum(phase[1][:2]),
                }
            )
    return {"costs": costs, "ratios": ratios}


def save(root, t):
    for name, rows in t.items():
        with (root / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def phases(root=ROOT):
    data = []
    for e in (64, 128):
        d = json.loads((root / f"hphases{e}.json").read_text())
        ref = json.loads((root / f"hfront{e}tuned.json").read_text())
        for field in ("selected", "experts", "tokens", "torch", "device"):
            assert d[field] == ref[field]
        assert d["width"] == (768 if e == 128 else 1024)
        for role in ("qkv", "out", "shared"):
            data.extend(phase_rows(e, role, d[role]))
    return data


def phase_rows(e, role, row):
    assert row["replays_per_sample"] == 12
    for mode in ("mx", "nv"):
        scores = row["checks"][mode]
        assert len(scores) == {"shared": 4, "qkv": 3, "out": 3, "routed": 5}[role]
        assert all(0.85 < c <= 1.00001 and 0 <= v < 0.6 for c, v in scores)
    for group, reverse in zip(row["groups"], (0, 1, 1, 0), strict=True):
        labels = "".join("A" if arm == "mx" else "B" for arm, *_ in group)
        assert labels == ("BAABABBA" if reverse ^ (e == 64) else "ABBABAAB")
        for arm, x, y, z in group:
            assert (
                arm in ("mx", "nv")
                and min(x, y) > 0
                and math.isclose(x + y, z, rel_tol=1e-5)
            )
    for index, phase in enumerate(("forward", "backward", "joint"), 1):
        a, b = (
            [[v[index] for v in g if v[0] == arm] for g in row["groups"]]
            for arm in ("mx", "nv")
        )
        groups = [median(x) / median(y) for x, y in zip(a, b, strict=True)]
        gain = 1 / median(1 / r for r in groups)
        assert (
            gain == row["speed"][index - 1] and min(groups) == row["worst"][index - 1]
        )
        limit = 1.2 if phase == "backward" and role in ("qkv", "out") else 1.35
        result = {
            "experts": e,
            "role": role,
            "phase": phase,
            "gain": gain,
            "minimum": min(groups),
            "pass": min(groups) >= limit if phase != "joint" else "",
        }
        for key, values in (("mx", a), ("nv", b)):
            ms = [x * 1000 for g in values for x in g]
            for q in (50, 95, 99):
                result[f"{key}_p{q}_us"] = quantile(ms, q / 100)
        yield result


def trajectories(root=ROOT, verify_data=False):
    verify = (
        learning.validator(
            Path("training_data/tinystories-train-00000.byte_tokens.npy")
        )
        if verify_data
        else None
    )
    rows, timings, summary = [], [], []
    for e in (64, 128):
        short = learning.load(root / f"hfront{e}tuned.json")
        pair = []
        previous = []
        for key in ("mx", "publish"):
            arm = learning.load(root / f"learn{e}{key}.json")
            prefix = short["arms"][key + "_new"]["history"]
            learning.audit(arm, e, "muon", 711, key, verify, study=ROOT, prefix=prefix)
            assert (
                arm["front"] == short["front"] and arm["selected"] == short["selected"]
            )
            old = learning.load(learning.ROOT / f"e{e}_muon" / f"{key}711.json")
            for attr in (
                "init",
                "zero",
                "validation",
                "data",
                "device",
                "tokens",
                "torch",
                "params",
            ):
                assert arm[attr] == old[attr]
            pair.append(arm)
            previous.append(old)
            timings.append(learning.performance(arm))
        learning.match(*pair)
        samples = list(learning.points(*pair))
        rows.extend(samples)
        old_samples = list(learning.points(*previous))
        for basis in ("data", "time"):
            late = [
                r
                for r in samples
                if r["mx_step"] in learning.LATE and r["basis"] == basis
            ]
            assert len(late) == 5
            for view in ("native", "bf16"):
                result = {"experts": e, "basis": basis, "view": view}
                for metric in ("loss", "accuracy"):
                    for arm in ("mx", "nv"):
                        col = f"{view}_{metric}_{arm}"
                        result[f"{metric}_{arm}"] = mean(r[col] for r in late)
                        if basis == "data":
                            old_mean = mean(
                                r[col]
                                for r in old_samples
                                if r["mx_step"] in learning.LATE
                                and r["basis"] == "data"
                            )
                            result[f"{metric}_{arm}_minus_prior"] = (
                                result[f"{metric}_{arm}"] - old_mean
                            )
                        else:
                            result[f"{metric}_{arm}_minus_prior"] = ""
                    result[f"{metric}_delta"] = (
                        result[f"{metric}_nv"] - result[f"{metric}_mx"]
                    )
                summary.append(result)
    return {"validation": rows, "runtime": timings, "late": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--verify-data", action="store_true")
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    if args.exact:
        save(args.root / "exact", tables(args.root, exact=True))
        raise SystemExit
    counts = tables(args.root)
    counts.update({"tuned_" + k: v for k, v in tables(args.root, tuned=True).items()})
    counts["phases"] = phases(args.root)
    counts.update(trajectories(args.root, args.verify_data))
    save(args.root, counts)
