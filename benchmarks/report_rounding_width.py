"""Audit D1024 training histories and summarize SiTU rounding by paired seed."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median

from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ORDERS, distribution, ratio
from .report_masked_dense import ROOT, verify
from .score_nvfp4_goal import quantile

DEFAULT = ROOT / "rounding_width"
KEYS = ("mx", "nn", "nearest")
CONTROL = {"mx": "A", "nn": "B"}
STEPS = tuple(range(105, 1501, 93))
SOURCES = (
    "masked_rounding_width.py",
    "verify_situ_streams.py",
    "train_masked_dense.py",
    "masked_precision_tail.py",
    "experimental_dense_inductor.py",
    "experimental_situ_eden.py",
    "compare_masked_updates.py",
)


def check_source(path, digest):
    # The training archive predates the zero-safe projection and SiTU
    # schedules. Keep the original bytes available for exact hash checks.
    if path.parent in (Path("rtx"), Path("rtx/kernels")):
        old = ROOT / "refresh/rounding" / (path.name + ".txt")
        if old.is_file() and sha256(old.read_bytes()).hexdigest() == digest:
            return
    assert digest == sha256(path.read_bytes()).hexdigest(), path.name


def valid(score):
    loss, acc = score
    return isfinite(loss) and loss > 0 and 0 <= acc <= 1


def validate(data, opt, seed):
    base = ROOT / "d1024"
    archive = (base / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(archive)
    verify(
        ref,
        opt,
        seed,
        width=1024,
        screen=sha256((base / "plans.json").read_bytes()).hexdigest(),
    )
    assert data["archive"] == sha256(archive).hexdigest()
    for key in (
        "opt",
        "seed",
        "torch",
        "device",
        "init",
        "data",
        "validation",
        "task",
        "screen",
        "recipe",
    ):
        assert data[key] == ref[key], key
    assert set(data["sources"]) == set(SOURCES)
    for name, digest in data["sources"].items():
        path = Path("rtx" if name.startswith("experimental_") else "benchmarks") / name
        check_source(path, digest)
    prior = json.loads(
        (
            ROOT / "directions/gradients/streams" / f"{opt}{seed}_nearest.json"
        ).read_bytes()
    )
    assert data["extra"] == prior["extra"] and data["extra"]["targets"] == 157696
    assert data["data"] == prior["data"] and data["validation"] == prior["validation"]
    assert data["rng"]["nn"] == data["rng"]["nearest"]
    assert len(bytes.fromhex(data["rng"]["nn"])) == 32
    assert data["history"]["nn"][0][:2] == data["history"]["nearest"][0][:2]
    assert data["history"]["nn"] != data["history"]["nearest"]
    reverse = (seed + OPTS.index(opt)) % 2
    assert tuple(data["setup"]) == (KEYS[::-1] if reverse else KEYS)
    rows = data["rows"]
    assert len(rows) == 48 and [r["group"] for r in rows] == [
        g for g in range(4) for _ in range(12)
    ]
    for i, left in enumerate(KEYS):
        for right in KEYS[i + 1 :]:
            order = "".join(
                "A" if r["key"] == left else "B"
                for r in rows
                if r["key"] in (left, right)
            )
            expected = "".join(ORDERS)
            assert order == (
                expected.translate(str.maketrans("AB", "BA")) if reverse else expected
            )
    for k in KEYS:
        setup = data["setup"][k]
        assert setup["peak"] >= setup["resident"] > 0 and setup["seconds"] > 0
        assert setup["changed"] == (16 if k == "nearest" else 0)
        if k != "mx":
            assert setup["counts"] == {"situ": 8, "bytes": 335560704, "projections": 16}
        assert len(data["history"][k]) == 1500 and all(
            valid([loss, acc]) and isfinite(norm) and norm > 0
            for loss, acc, norm in data["history"][k]
        )
        arm = [r for r in rows if r["key"] == k]
        assert tuple(r["step"] for r in arm) == STEPS
        for r in arm:
            assert valid(r["native"]) and len(r["phase_ms"]) == 3
            assert all(
                isfinite(v) and v > 0
                for v in (*r["phase_ms"], r["wall_ms"], r["gpu_ms"])
            )
            assert ("common" in r) == (r["step"] in STEPS[3::4])
            if "common" in r:
                assert valid(r["common"])
        for window in ("start_scores", "additional"):
            s = data[window]
            assert valid(s["native"][k]) and valid(s["common"][k])
            assert s["native"]["mx"] == s["common"]["mx"]
        if k in CONTROL:
            letter = CONTROL[k]
            assert data["history"][k] == ref["history"][letter]
            assert data["start_scores"]["native"][k] == ref["start_scores"][letter]
            original = [r for r in ref["rows"] if r["arm"] == letter]
            for old, new in zip(original, arm, strict=True):
                assert old["native"] == new["native"]
                if "common" in new:
                    assert old.get("common", old["native"]) == new["common"]


def speed(rows, ref, key):
    def center(g, k):
        times = [r["wall_ms"] for r in rows if r["group"] == g and r["key"] == k]
        assert len(times) == 4
        return median(times)

    return [center(g, ref) / center(g, key) for g in range(4)]


def learning(data, key):
    """Match training time conservatively at recorded 93-step boundaries."""

    def clock(k):
        elapsed = 0.0
        for row in data["rows"]:
            if row["key"] == k:
                elapsed += row["wall_ms"] * 93 / 1000
                yield elapsed, row

    baseline = list(clock("mx"))
    result = []
    for (elapsed, sample), (_, same_step) in zip(clock(key), baseline, strict=True):
        offered, control = next(p for p in baseline if p[0] >= elapsed)
        step = sample["step"]
        assert step == same_step["step"]
        window = data["history"][key][step - 93 : step]
        result.append(
            {
                "optimizer": data["opt"],
                "seed": data["seed"],
                "variant": key,
                "step": step,
                "elapsed_s": elapsed,
                "mx_step": control["step"],
                "mx_extra_s": offered - elapsed,
                "loss": sample["native"][0],
                "accuracy": sample["native"][1],
                "matched_step_delta": sample["native"][0] - same_step["native"][0],
                "matched_time_delta": sample["native"][0] - control["native"][0],
                "pre_clip_median": median(row[2] for row in window),
                "pre_clip_max": max(row[2] for row in window),
            }
        )
    return result


def summarize(data, key):
    rows = data["rows"]
    arm = [r for r in rows if r["key"] == key]
    vs_mx = speed(rows, "mx", key)
    vs_nn = speed(rows, "nn", key)
    setup = data["setup"][key]
    points = learning(data, key)
    grads = [v[2] for v in data["history"][key]]
    result = {
        "optimizer": data["opt"],
        "seed": data["seed"],
        "variant": key,
        "extra_loss": data["additional"]["native"][key][0],
        "extra_accuracy": data["additional"]["native"][key][1],
        "common_loss": data["additional"]["common"][key][0],
        "common_accuracy": data["additional"]["common"][key][1],
        "held_loss": arm[-1]["native"][0],
        "late_loss": mean(r["native"][0] for r in arm[-4:]),
        "time_loss_delta": points[-1]["matched_time_delta"],
        "late_time_loss_delta": mean(r["matched_time_delta"] for r in points[-4:]),
        "tokens_per_second": 8192000 / mean(r["wall_ms"] for r in arm),
        "grad_median": median(grads),
        "grad_p95": quantile(grads, 0.95),
        "grad_max": max(grads),
        "clip_fraction": mean(g > 1 for g in grads),
        "vs_mx": ratio(vs_mx),
        "vs_nn": ratio(vs_nn),
        "mx_pass": sum(v >= 1.3 for v in vs_mx),
        "nn_wins": sum(v > 1 for v in vs_nn),
        "resident_mib": setup["resident"] / 2**20,
        "peak_mib": setup["peak"] / 2**20,
        "increment_mib": max(r["peak_extra"] for r in arm) / 2**20,
    }
    for name in ("wall_ms", "gpu_ms"):
        result.update(distribution([r[name] for r in arm], name))
    for i, name in enumerate(("forward", "backward", "optimizer")):
        result[name + "_ms"] = median(r["phase_ms"][i] for r in arm)
    return result


def report(root):
    seeds, aggregates, groups, curves = [], [], [], []
    for opt in OPTS:
        for seed in SEEDS:
            data = json.loads((root / f"{opt}{seed}.json").read_bytes())
            validate(data, opt, seed)
            for key in KEYS:
                seeds.append(summarize(data, key))
                curves.extend(learning(data, key))
                for g, (a, b) in enumerate(
                    zip(
                        speed(data["rows"], "mx", key),
                        speed(data["rows"], "nn", key),
                        strict=True,
                    )
                ):
                    groups.append(
                        {
                            "optimizer": opt,
                            "seed": seed,
                            "variant": key,
                            "group": g,
                            "vs_mx": a,
                            "vs_nn": b,
                        }
                    )

        def subset(k, optimizer=opt):
            return [
                s for s in seeds if s["optimizer"] == optimizer and s["variant"] == k
            ]

        for key in KEYS:
            arm = subset(key)
            result = {"optimizer": opt, "variant": key}
            for col in list(arm[0])[3:]:
                reduce = (
                    sum
                    if col in ("mx_pass", "nn_wins")
                    else mean
                    if "loss" in col or "accuracy" in col
                    else median
                )
                result[col] = reduce(s[col] for s in arm)
            for col in ("extra_loss", "common_loss", "late_loss", "held_loss"):
                result[col + "_wins_vs_nn"] = sum(
                    a[col] < b[col] for a, b in zip(arm, subset("nn"), strict=True)
                )
            aggregates.append(result)
    for name, rows in (
        ("seeds", seeds),
        ("groups", groups),
        ("summary", aggregates),
        ("curves", curves),
    ):
        write(root / (name + ".csv"), rows)
    return aggregates


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    for s in report(p.parse_args().root):
        print(
            s["optimizer"],
            s["variant"],
            *[
                round(s[k], 6)
                for k in ("extra_loss", "common_loss", "late_loss", "vs_mx", "vs_nn")
            ],
        )
