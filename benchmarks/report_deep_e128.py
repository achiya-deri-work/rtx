"""Audit paired training and actual same-time endpoints for the eight-block E128."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .report_masked_e128 import (
    OPTS,
    ROOT,
    SEEDS,
    TOKENS,
    measure,
    valid,
    verify_pair,
    write,
)


def read(path):
    return json.loads(path.read_bytes())


def verify(d, opt, seed, anchor):
    assert d["depth"] == 8 and d["capacity_steps"] == 2400
    assert d["params"] == 2 * anchor["params"] - (258 + 1) * 768
    assert d["shared_pool"] and d["plan_calls"] >= 16 and not d["repairs"]
    for field in ("device", "torch", "validation", "data", "screen"):
        assert d[field] == anchor[field]
    assert d["task"] == dict(anchor["task"], train_bytes=d["task"]["train_bytes"])
    assert d["recipe"] == dict(
        anchor["recipe"],
        qb=8192,
        repair=8192,
        depth=8,
        price={"steps": 1, "jitter": 0.05, "bins": 2048},
        pools=4,
        bias_offset=-2.0,
        sinkhorn_steps=5,
    )
    for role in (
        "qkv",
        "o",
        "shared",
        "routed",
        "shared_dx",
        "shared_output",
        "mx_dx",
        "mx_output",
    ):
        assert d["counts"][role] >= 8
    return verify_clock(d, opt, seed)


def verify_clock(d, opt, seed):
    """Check the paired windows and continuation independently of router binding."""
    history = d["history"]
    paired = dict(d, history={"A": history["A"], "B": history["B"][:1500]})
    verify_pair(paired, opt, seed, TOKENS)
    times = {
        k: sum(r["wall_ms"] for r in d["rows"] if r["arm"] == k) * 93 for k in "AB"
    }
    assert times == d["paired_ms"]
    step = 1500
    elapsed = times["B"]
    for r in d["tail"]:
        expected = min(
            93,
            2400 - step,
            int((times["A"] - elapsed) / (elapsed / (step - 12)) * 0.98) - 1,
        )
        assert r["count"] == expected and expected > 0
        step += expected
        assert step == r["step"]
        assert 0 < r["gpu_ms_per_step"] < float("inf") and 0 < r["wall_ms"] < float(
            "inf"
        )
        elapsed += r["wall_ms"]
    assert (
        step == 2400
        or int((times["A"] - elapsed) / (elapsed / (step - 12)) * 0.98) <= 1
    )
    assert elapsed == d["nv_total_ms"] and elapsed / times["A"] == d["clock_fraction"]
    assert len(history["B"]) == step == d["equal_clock"]["step"] > 1500
    assert all(
        valid((loss, acc)) and isfinite(grad) and grad > 0
        for loss, acc, grad in history["B"][1500:]
    )
    assert d["equal_data"]["step"] == 1500 and valid(d["mx_wide"])
    assert d["extra"]["seed"] == 19874
    assert d["extra"]["targets"] == 630784 and d["extra"]["start"] >= 2400 * TOKENS
    assert d["extra"]["stop"] - d["extra"]["start"] == 128 * TOKENS
    timing, row, series = measure(paired)
    loss, acc = d["mx_wide"]
    row.update(
        groups_passed=sum(r >= 1.25 for r in d["ratios"]["wall_ms"]),
        mx_loss=loss,
        mx_error_pct=100 * (1 - acc),
        mx_seconds=times["A"] / 1000,
        nv_equal_data_seconds=times["B"] / 1000,
        nv_equal_clock_seconds=elapsed / 1000,
        clock_fraction=d["clock_fraction"],
        within_budget=0.995 <= d["clock_fraction"] <= 1.0,
        nv_steps=step,
    )
    for tag in ("equal_data", "equal_clock"):
        for key in ("nv", "nv_as_mx"):
            score = d[tag][key]
            assert valid(score)
            row[f"{tag}_{key}_loss"] = score[0]
            row[f"{tag}_{key}_error_pct"] = 100 * (1 - score[1])
            row[f"{tag}_{key}_delta_loss"] = score[0] - loss
            row[f"{tag}_{key}_delta_error_pp"] = 100 * (acc - score[1])
    return timing, row, series


def verify_data(d, corpus):
    import numpy as np

    from .e32_masked import corrupt

    raw = np.load(corpus, mmap_mode="r")
    assert raw.ndim == 1
    assert sha256(raw[: 2400 * TOKENS]).hexdigest() == d["task"]["train_bytes"]
    check = d["extra"]
    assert len(raw) - check["stop"] == 16 * TOKENS
    regular = raw[check["stop"] :].reshape(-1, 64, 512)
    assert sha256(regular).hexdigest() == d["task"]["validation_bytes"]
    assert sha256(corrupt(regular, 19873)).hexdigest() == d["validation"]
    extra = raw[check["start"] : check["stop"]].reshape(-1, 64, 512)
    assert sha256(extra).hexdigest() == check["bytes"]
    assert sha256(corrupt(extra, 19874)).hexdigest() == check["inputs"]
    raw = raw[: d["equal_clock"]["step"] * TOKENS].reshape(-1, 64, 512)
    masked = corrupt(raw, 8000 + d["seed"])
    assert sha256(masked[:1500]).hexdigest() == d["data"]
    assert sha256(masked).hexdigest() == d["consumed"]


def report(folder, seeds, corpus=None, isolated=False):
    rows, phases, curves, checks = [], [], [], []
    for seed in seeds:
        identity = None
        for opt in OPTS:
            prefix = f"{opt}{seed}"
            d = read(folder / f"{prefix}.json")
            anchor = read(ROOT / f"{prefix}.json")
            phase, row, series = verify(d, opt, seed, anchor)
            shared = [d[k] for k in ("init", "data", "task", "validation", "extra")]
            if identity is None:
                identity = shared
            assert shared == identity
            if corpus:
                verify_data(d, corpus)
            if isolated and seed == 741:
                for arm in "AB":
                    x = read(folder / f"{prefix}_{arm}.json")
                    assert all(
                        x[k] == d[k] for k in ("device", "torch", "init", "seed", "opt")
                    )
                    assert x["arm"] == arm and x["steps"] == 384
                    assert x["history"] == d["history"][arm][:384]
                    (end,) = (
                        v for v in d["rows"] if v["arm"] == arm and v["step"] == 384
                    )
                    assert x["score"] == end["native"]
                    checks.append(
                        {k: v for k, v in x.items() if k not in ("history", "score")}
                    )
            rows.append(row)
            phases.extend(phase)
            curves.extend(series)
            print(
                opt,
                seed,
                *(
                    round(row[k], 5)
                    for k in (
                        "wall_ms_speed",
                        "wall_ms_min",
                        "nv_steps",
                        "clock_fraction",
                        "equal_data_nv_delta_error_pp",
                        "equal_clock_nv_delta_error_pp",
                    )
                ),
            )
    for name, values in (
        ("updates", phases),
        ("seeds", rows),
        ("curves", curves),
        ("isolated", checks),
    ):
        if values:
            write(folder / f"{name}.csv", values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--isolated", action="store_true")
    a = p.parse_args()
    report(a.folder, a.seeds, a.corpus, a.isolated)
