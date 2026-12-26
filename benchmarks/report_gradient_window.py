"""Audit selective gradient trajectories, handoffs and grouped wall/GPU times."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from . import report_situ_transfer as ref
from .report_e32_stack import distribution, ratio
from .report_e32_traces import write
from .report_situ_angle import order

ROOT = ref.ROOT / "window"
SINGLE = ("qkv_dx", "out_dx", "situ_dx", "qk_dw", "v_dw", "out_dw", "gu_dw", "down_dw")
MASKS = {
    "native": [],
    "all": list(SINGLE),
    "dx": list(SINGLE[:3]),
    "dw": list(SINGLE[3:]),
    "attention": ["qkv_dx", "out_dx", "qk_dw", "v_dw", "out_dw"],
    "situ": ["situ_dx", "gu_dw", "down_dw"],
    **{k: [k] for k in SINGLE},
}
ARMS = ("mx", "s16", "long", "early")


def finite(rows, n, cols=2):
    v = np.asarray(rows)
    assert v.shape == (n, cols) and np.isfinite(v).all()
    assert (v[:, 0] > 0).all() and (v[:, 1] >= 0).all() and (v[:, 1] <= 1).all()
    if cols == 3:
        assert (v[:, 2] > 0).all()


def validate_screen(d, base, raw):
    assert d["archive"] == sha256(raw).hexdigest()
    for key in ("seed", "opt", "torch", "device"):
        assert d[key] == base[key]
    assert d["masks"] == MASKS and d["steps"] == [64, 100, 150, 160]
    outcomes = d["results"]
    assert outcomes.keys() == MASKS.keys()
    nv = outcomes["native"]
    assert nv["history"] == base["history"]["s16"][12:160]
    assert len(bytes.fromhex(nv["rng"])) == 32
    for result in outcomes.values():
        finite(result["history"], 148, 3)
        finite(result["scores"], 4)
        assert result["rng"] == nv["rng"]
        assert result["history"][0][:2] == nv["history"][0][:2]
    # A single FP32 norm can coincide even when the gradients differ.
    assert len({tuple(map(tuple, r["history"][:2])) for r in outcomes.values()}) == len(
        MASKS
    )


def validate_training(d, screen, raw, base):
    assert d["study"] == sha256(raw).hexdigest()
    assert (
        d["source"]["early_gradient_window.py"]
        == screen["source"]["early_gradient_window.py"]
    )
    for key in ("seed", "opt", "torch", "device"):
        assert d[key] == base[key]
    assert d["final"].keys() == d["setup"].keys() == set(ARMS)
    assert set(d["history"]) == {"early", "long"}
    for k in ("mx", "s16"):
        assert d["final"][k] == base["final"][k]
    for k in ("early", "long"):
        assert d["final"][k]["rng"] == base["final"]["s16"]["rng"]
        finite([d["final"][k][s] for s in ("native", "common")], 2)
        history = d["history"][k]
        finite(history, 1500, 3)
        assert history[:12] == base["history"]["s16"][:12]
        assert history[12:160] == screen["results"]["out_dx"]["history"]
    assert d["history"]["early"][160][:2] == d["history"]["long"][160][:2]
    assert d["history"]["early"][160][2] != d["history"]["long"][160][2]
    assert len(d["checks"]) == 4 and len(d["rows"]) == 60
    start = 0
    steps = dict.fromkeys(ARMS, 12)
    for g, end in enumerate((160, 607, 1054, 1500)):
        keys = ARMS if g else ARMS[:3]
        rows = d["rows"][start : start + 4 * len(keys)]
        start += len(rows)
        assert [r["key"] for r in rows] == order(keys, g, base["reverse"])
        count = {k: [] for k in keys}
        for row in rows:
            k = row["key"]
            assert row["group"] == g
            steps[k] += row["count"]
            count[k].append(row["count"])
            assert steps[k] == row["step"]
            values = [row["wall_ms"], row["gpu_ms"], *row["phase_ms"]]
            assert len(values) == 5 and np.isfinite(values).all() and min(values) > 0
        expected = [
            [37] * 4,
            [112, 112, 112, 111],
            [112, 112, 112, 111],
            [112, 112, 111, 111],
        ][g]
        assert all(count[k] == expected and steps[k] == end for k in keys)
        checkpoint = d["checks"][g]
        assert checkpoint["step"] == end
        finite(list(checkpoint["scores"].values()), 4)
        if g == 0:
            steps["early"] = end
            assert (
                checkpoint["scores"]["early"]
                == checkpoint["scores"]["long"]
                == screen["results"]["out_dx"]["scores"][-1]
            )
            assert (
                checkpoint["scores"]["s16"] == screen["results"]["native"]["scores"][-1]
            )
        if g == 3:
            for k in ("s16", "mx"):
                assert checkpoint["scores"][k] == base["checks"][-1]["scores"][k]


def screen_rows(d):
    nv = d["results"]["native"]
    for k, r in d["results"].items():
        row = {"optimizer": d["opt"], "seed": d["seed"], "arm": k}
        for i, step in enumerate(d["steps"]):
            row[f"loss_{step}"] = r["scores"][i][0]
            row[f"delta_{step}"] = r["scores"][i][0] - nv["scores"][i][0]
            row[f"acc_delta_{step}"] = 100 * (r["scores"][i][1] - nv["scores"][i][1])
        row["train_delta_51_150"] = mean(
            a[0] - b[0]
            for a, b in zip(r["history"][38:138], nv["history"][38:138], strict=True)
        )
        row["peak_norm"] = max(v[2] for v in r["history"])
        yield row


def load_screen(root, opt, seed):
    filename = f"{opt}{seed}.json"
    orig = (ref.ROOT / filename).read_bytes()
    base = json.loads(orig)
    ref.check(base, opt, seed)
    raw = (root / filename).read_bytes()
    d = json.loads(raw)
    validate_screen(d, base, orig)
    return base, d, raw


def per_seed(d, arm):
    row = {"optimizer": d["opt"], "seed": d["seed"], "arm": arm}
    samples = [
        r
        for r in d["rows"]
        if r["key"] == arm
        or (arm == "early" and r["key"] == "long" and r["group"] == 0)
    ]
    assert len(samples) == 16 and sum(r["count"] for r in samples) == 1488
    row["setup_peak_mib"] = d["setup"][arm]["peak"] / 2**20
    for key in ("native", "common"):
        l, a = d["final"][arm][key]
        row[key + "_loss"] = l
        row[key + "_accuracy"] = a * 100
        for base in ("mx", "s16"):
            b, c = d["final"][base][key]
            row[key + "_loss_vs_" + base] = l - b
            row[key + "_acc_vs_" + base] = (a - c) * 100
    for field in ("wall_ms", "gpu_ms"):
        row.update(distribution([r[field] for r in samples], field))
        total = sum(r["count"] * r[field] for r in samples)
        row[field + "_sum"] = total
        for base in ("mx", "s16"):
            row[field + "_vs_" + base] = (
                sum(r["count"] * r[field] for r in d["rows"] if r["key"] == base)
                / total
            )
    return row


def grouped(d, arm):
    for g in range(4):
        actual = "long" if g == 0 and arm == "early" else arm
        rows = [r for r in d["rows"] if r["group"] == g]
        row = {
            "optimizer": d["opt"],
            "seed": d["seed"],
            "arm": arm,
            "group": g,
            "shared": int(arm == "early" and g == 0),
        }
        for field in ("wall_ms", "gpu_ms"):
            center = {
                k: median(r[field] for r in rows if r["key"] == k)
                for k in (actual, "mx", "s16")
            }
            row[field] = center[actual]
            for base in ("mx", "s16"):
                row[field + "_vs_" + base] = center[base] / center[actual]
        for j, k in enumerate(("forward", "backward", "optimizer_ms")):
            row[k] = median(r["phase_ms"][j] for r in rows if r["key"] == actual)
        yield row


def report(root=ROOT, out=ROOT):
    screens, summary, seeds, groups, checks, results = [], [], [], [], [], []
    samples = []
    fingerprints = None
    for opt in ref.LOCKED:
        for seed in ref.SEEDS:
            base, s, raw = load_screen(root, opt, seed)
            d = json.loads((root / "follow" / f"{opt}{seed}.json").read_bytes())
            validate_training(d, s, raw, base)
            if fingerprints is None:
                fingerprints = (s["source"], d["source"])
            assert fingerprints == (s["source"], d["source"])
            screens.extend(screen_rows(s))
            for r in d["rows"]:
                samples.append(
                    {
                        "optimizer": opt,
                        "seed": seed,
                        "arm": r["key"],
                        "group": r["group"],
                        "end": r["step"],
                        "count": r["count"],
                        "wall_ms_per_step": r["wall_ms"],
                        "gpu_ms_per_step": r["gpu_ms"],
                        "window_host_excess_ms": r["count"]
                        * (r["wall_ms"] - r["gpu_ms"]),
                    }
                )
            for arm in ARMS:
                seeds.append(per_seed(d, arm))
                groups.extend(grouped(d, arm))
                for point in d["checks"]:
                    l, a = point["scores"][arm]
                    checks.append(
                        {
                            "optimizer": opt,
                            "seed": seed,
                            "arm": arm,
                            "step": point["step"],
                            "loss": l,
                            "accuracy": a * 100,
                        }
                    )
        for k in MASKS:
            block = [r for r in screens if r["optimizer"] == opt and r["arm"] == k]
            summary.append(
                {
                    "optimizer": opt,
                    "arm": k,
                    **{
                        field: mean(r[field] for r in block)
                        for field in (
                            "delta_64",
                            "delta_100",
                            "delta_150",
                            "delta_160",
                            "acc_delta_160",
                            "train_delta_51_150",
                        )
                    },
                    "sd_160": stdev(r["delta_160"] for r in block),
                    "wins_160": sum(r["delta_160"] < 0 for r in block),
                }
            )
        for k in ARMS:
            rows = [r for r in seeds if r["optimizer"] == opt and r["arm"] == k]
            times = [r for r in groups if r["optimizer"] == opt and r["arm"] == k]
            result = {"optimizer": opt, "arm": k}
            for key in ("native", "common"):
                for metric in (
                    "loss",
                    "accuracy",
                    "loss_vs_s16",
                    "loss_vs_mx",
                    "acc_vs_s16",
                    "acc_vs_mx",
                ):
                    field = key + "_" + metric
                    result[field] = mean(r[field] for r in rows)
                gap = key + "_loss_vs_s16"
                result[key + "_wins"] = sum(r[gap] < 0 for r in rows)
                result[key + "_sd"] = stdev(r[gap] for r in rows)
            for clock in ("wall_ms", "gpu_ms"):
                rates = [r[clock + "_vs_mx"] for r in times]
                result[clock + "_group_ratio"] = ratio(rates)
                result[clock + "_min"] = min(rates)
                for control in ("mx", "s16"):
                    result[clock + "_total_vs_" + control] = median(
                        r[clock + "_vs_" + control] for r in rows
                    )
            result["passing"] = sum(
                min(r["wall_ms_vs_mx"], r["gpu_ms_vs_mx"]) >= 1.25 for r in times
            )
            results.append(result)
    for name, rows in (
        ("screen", screens),
        ("ranking", summary),
        ("seeds", seeds),
        ("groups", groups),
        ("checks", checks),
        ("summary", results),
        ("windows", samples),
    ):
        write(out / (name + ".csv"), rows)
    template = Path(__file__).with_name("gradient_window.html").read_text()
    payload = json.dumps(
        {"screen": screens, "seeds": seeds, "groups": groups},
        allow_nan=False,
        separators=(",", ":"),
    )
    (out / "index.html").write_text(template.replace("__RESULTS__", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = p.parse_args()
    report(args.root, args.root)
