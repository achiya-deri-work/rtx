"""Check the E128 masked-byte runs and compare fixed updates and training clocks."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ORDERS, distribution, ratio
from .report_situ_h128_learning import valid

ROOT = Path("docs/nvfp4_goal/masked_e128")
TOKENS = 32768


def verify_data(corpus, d, tokens=TOKENS):
    import numpy as np

    from .e32_masked import corrupt

    raw = np.load(corpus, mmap_mode="r")
    assert raw.ndim == 1 and len(raw) >= 1516 * tokens
    for key, data, seed in (
        ("data", raw[: 1500 * tokens], 8000 + d["seed"]),
        ("validation", raw[-16 * tokens :], 19873),
    ):
        assert (
            sha256(data).hexdigest()
            == d["task"]["train_bytes" if key == "data" else "validation_bytes"]
        )
        masked = corrupt(data.reshape(-1, tokens // 512, 512), seed)
        assert sha256(masked).hexdigest() == d[key]


def verify(d, opt, seed):
    assert d["opt"] == opt and d["seed"] == seed and not d["repairs"]
    assert d["steps"] == 1500 and d["repeats"] == 93 and d["params"] == 165584904 + 768
    assert d["recipe"] == {
        "qk_norm": "rms",
        "attention": "bidirectional_bf16",
        "sinkhorn": 512,
        "qb": 32768,
        "repair": 32768,
        "A": "mxfp8",
        "B": "nvfp4_grouped",
    }
    for k in (
        "qkv",
        "o",
        "shared",
        "routed",
        "shared_dx",
        "shared_output",
        "mx_dx",
        "mx_output",
    ):
        assert d["counts"][k] >= 4, k
    verify_pair(d, opt, seed, TOKENS)


def verify_pair(d, opt, seed, tokens):
    assert d["opt"] == opt and d["seed"] == seed
    assert d["steps"] == 1500 and d["repeats"] == 93
    batch = tokens // 512
    expected = {
        "objective": "bidirectional_masked_bytes",
        "mask": 257,
        "hidden_per_sequence": 77,
        "sequence": 512,
        "targets_per_step": batch * 77,
        "validation_targets": 16 * batch * 77,
        "mask_seed": 8000 + seed,
        "validation_seed": 19873,
    }
    assert all(d["task"][k] == v for k, v in expected.items())
    for key in ("init", "data", "validation", "screen"):
        assert len(bytes.fromhex(d[key])) == 32
    reverse = (seed + OPTS.index(opt)) % 2
    assert list(d["setup"]) == list("BA" if reverse else "AB")
    assert all(valid(d["start_scores"][k]) for k in "AB")
    assert d["history"]["A"] != d["history"]["B"]
    assert d["orders"] == [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in ORDERS
    ]
    for arm in "AB":
        assert len(d["history"][arm]) == d["steps"]
        assert all(
            valid((loss, acc)) and isfinite(grad) and grad > 0
            for loss, acc, grad in d["history"][arm]
        )
        assert 0 < d["setup"][arm]["resident"] <= d["setup"][arm]["peak_extra"]
    cursor = {"A": 12, "B": 12}
    for i, (letter, r) in enumerate(zip("".join(d["orders"]), d["rows"], strict=True)):
        cursor[letter] += 93
        assert (r["step"], r["group"], r["arm"]) == (cursor[letter], i // 8, letter)
        assert valid(r["native"]) and r["peak_extra"] >= 0
        assert len(r["phase_ms"]) == 3 and all(
            0 < x < float("inf") for x in [*r["phase_ms"], r["gpu_ms"], r["wall_ms"]]
        )
        assert ("common" in r) == (letter == "B" and (r["step"] - 12) % 372 == 0)
        if "common" in r:
            assert valid(r["common"])
    assert cursor == {"A": 1500, "B": 1500}


def measure(d, tokens=TOKENS):
    tag = {"optimizer": d["opt"], "seed": d["seed"]}
    table = []
    clocks = {}
    for k in "AB":
        rows = [r for r in d["rows"] if r["arm"] == k]
        now = 0.0
        clocks[k] = []
        for r in rows:
            now += r["wall_ms"] * d["repeats"] / 1000
            clocks[k].append((now, r["step"], *r["native"]))
        row = {
            **tag,
            "precision": "mx" if k == "A" else "nv",
            "setup_peak_mib": d["setup"][k]["peak_extra"] / 2**20,
            "resident_mib": d["setup"][k]["resident"] / 2**20,
            "window_extra_mib": max(r["peak_extra"] for r in rows) / 2**20,
            "wall_ktps": tokens / mean(r["wall_ms"] for r in rows),
            "max_grad": max(r[2] for r in d["history"][k]),
            "clip_fraction": mean(r[2] > 1 for r in d["history"][k]),
        }
        for key in ("gpu_ms", "wall_ms"):
            row.update(distribution([r[key] for r in rows], key))
        for name, vals in zip(
            ("f_ms", "b_ms", "opt_ms"),
            zip(*(r["phase_ms"] for r in rows), strict=True),
            strict=True,
        ):
            row.update(distribution(vals, name))
        table.append(row)
    summary = {**tag}
    for clock in ("gpu_ms", "wall_ms"):

        def group(g, k, clock=clock):
            return median(
                r[clock] for r in d["rows"] if r["group"] == g and r["arm"] == k
            )

        paired = [group(i, "A") / group(i, "B") for i in range(4)]
        assert paired == d["ratios"][clock]
        summary[clock + "_speed"] = ratio(paired)
        summary[clock + "_min"] = min(paired)
    results = []
    for mx, nv in zip(clocks["A"], clocks["B"], strict=True):
        assert mx[1] == nv[1]
        future = next((v for v in clocks["A"] if v[0] >= nv[0]), None)
        row = {
            **tag,
            "step": mx[1],
            "mx_s": mx[0],
            "nv_s": nv[0],
            "mx_loss": mx[2],
            "nv_loss": nv[2],
            "loss_delta": nv[2] - mx[2],
            "mx_acc": mx[3],
            "nv_acc": nv[3],
            "acc_pp": 100 * (nv[3] - mx[3]),
            "common_loss": None,
            "common_acc": None,
            "mx_time_step": None,
            "mx_extra_s": None,
            "time_loss_delta": None,
            "time_acc_pp": None,
        }
        if future:
            row.update(
                mx_time_step=future[1],
                mx_extra_s=future[0] - nv[0],
                time_loss_delta=nv[2] - future[2],
                time_acc_pp=100 * (nv[3] - future[3]),
            )
        if (nv[1] - 12) % 372 == 0:
            (ck,) = [r for r in d["rows"] if r["arm"] == "B" and r["step"] == nv[1]]
            row["common_loss"], row["common_acc"] = ck["common"]
        results.append(row)
    return table, summary, results


def report(root, corpus=None, *, tokens=TOKENS, verify_run=verify):
    runs, curves, timing, summary = [], [], [], []
    identities = {}
    devices = {}
    metadata = None
    for opt in OPTS:
        samples = []
        for seed in SEEDS:
            d = json.loads((root / f"{opt}{seed}.json").read_text())
            verify_run(d, opt, seed)
            assert devices.setdefault(opt, d["device"]) == d["device"]
            if metadata is None:
                metadata = d["torch"], d["screen"], d["sources"]
            assert metadata == (d["torch"], d["screen"], d["sources"])
            identity = [
                d[k]
                for k in (
                    "init",
                    "data",
                    "validation",
                    "task",
                )
            ]
            if corpus and seed not in identities:
                verify_data(corpus, d, tokens)
            assert identities.setdefault(seed, identity) == identity
            per_arm, row, series = measure(d, tokens)
            timing.extend(per_arm)
            curves.extend(series)
            end = series[-1]
            row.update(
                {
                    k: end[k]
                    for k in ("loss_delta", "acc_pp", "time_loss_delta", "time_acc_pp")
                }
            )
            row["common_delta"] = end["common_loss"] - end["mx_loss"]
            row["common_acc_pp"] = 100 * (end["common_acc"] - end["mx_acc"])
            row["mx_time_step"] = end["mx_time_step"]
            row["mx_extra_s"] = end["mx_extra_s"]
            runs.append(row)
            samples.append(row)
        summary.append(
            {
                "optimizer": opt,
                "median_speed": median(r["wall_ms_speed"] for r in samples),
                "min_group": min(r["wall_ms_min"] for r in samples),
                "sd_loss": stdev(r["loss_delta"] for r in samples),
                **{
                    key: mean(r[key] for r in samples)
                    if all(r[key] is not None for r in samples)
                    else None
                    for key in (
                        "loss_delta",
                        "acc_pp",
                        "common_delta",
                        "common_acc_pp",
                        "time_loss_delta",
                        "time_acc_pp",
                    )
                },
            }
        )
    assert len(set(devices.values())) == 2
    assert all(len({s[i] for s in identities.values()}) == 3 for i in (0, 1))
    assert len({s[2] for s in identities.values()}) == 1
    for name, rows in (
        ("updates", timing),
        ("curves", curves),
        ("seeds", runs),
        ("summary", summary),
    ):
        write(root / f"{name}.csv", rows)
    return curves, timing, runs, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    report(args.root, args.corpus)
