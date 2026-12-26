"""Reproduce the SiTU channel ablation from independent histories and fixed-state replays."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
from unittest.mock import patch

import numpy as np

from . import report_masked_gradient_trace as traced
from . import report_situ_tokens as prior
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ratio
from .report_situ_angle import digest

DEFAULT = prior.DEFAULT.parent / "channels"
PLANS = {
    "16": [16, 16, 16],
    "1": [16, 16, 1],
    "down": [1, 16, 16],
    "gate": [16, 1, 16],
    "both": [1, 1, 16],
    "four": [4, 4, 16],
    "all": [1, 1, 1],
}
KEYS = ("mx", *PLANS)
TABLES = (
    "summary",
    "seeds",
    "groups",
    "clock",
    "curves",
    "replay",
    "spikes",
    "effects",
)
PARTS = {
    "all": slice(None),
    "qk": slice(16),
    "v": slice(16, 24),
    "o": slice(24, 25),
    "situ": slice(25, None),
    "gate": slice(25, 26),
    "up": slice(26, 27),
    "down": slice(27, None),
}


def training(root, opt, seed):
    ctrl = prior.load(prior.DEFAULT, opt, seed)
    with patch.object(prior, "KEYS", KEYS):
        r = prior.load(root, opt, seed)
        times = list(prior.groups(r))
    assert r["plans"] == PLANS
    assert r["channel_sources"] == {
        name: digest(Path(__file__).with_name(name))
        for name in ("masked_situ_channels.py", "situ_channel_rotation.py")
    }
    for k in KEYS[:3]:
        assert r["history"][k] == ctrl["history"][k]
        for f in ("native", "common"):
            assert r["final"][f][k] == ctrl["final"][f][k]
        for a, b in zip(r["checks"], ctrl["checks"], strict=True):
            assert a["scores"][k] == b["scores"][k]
    for t in times:
        k, g = t["span"], t["group"]
        setup = r["setup"][k]
        assert setup["seconds"] > 0 and setup["peak"] >= setup["resident"] > 0
        a = np.array(
            [
                row["phase_ms"]
                for row in r["rows"]
                if row["key"] == k and row["group"] == g
            ]
        )
        assert a.shape == (4, 3) and np.isfinite(a).all() and a.min() > 0
        for col, values in zip(("fwd", "bwd", "optimizer"), a.T, strict=True):
            t[col] = median(values)
    return r, times


def read(root, opt, seed):
    p = root / f"tokens_{opt}{seed}.npz"
    with np.load(p, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    assert meta["source"] == {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "trace_situ_channels.py",
            "masked_gradient_trace.py",
            "masked_precision_tail.py",
        )
    }
    assert meta["run"] == digest(p.with_suffix(".json"))
    m, control = traced.read(traced.DEFAULT, opt, seed)
    assert (meta["opt"], meta["seed"]) == (opt, seed)
    assert (
        tuple(meta["keys"]) == KEYS[1:]
        and meta["fields"] == m["fields"]
        and meta["steps"] == m["steps"]
    )
    assert data.shape == (25, len(PLANS), len(meta["fields"]), 6, 28, 6)
    assert np.isfinite(data).all() and data.min() >= 0
    assert np.array_equal(data[:, 0], control[:, 0])
    for j in (0, 3):
        assert (data[..., j] == data[:, :1, ..., j]).all()
    assert not data[:, :, 0, :, :, 2].any()
    raw = data[:, :, meta["fields"].index("raw")]
    assert np.array_equal(raw[:, 0, :, :25], raw[:, 1, :, :25])
    assert np.array_equal(raw[:, 4, :, :25], raw[:, 6, :, :25])
    return np.array(meta["steps"]), meta["fields"], data


def replay(opt, steps, fields, data):
    # Each sample has a separate reference norm. Pool components within one
    # replay, then compare each alternative to its own span-16 observation.
    for window, mask in (("early", steps <= 64), ("late", steps >= 384)):
        for stage in fields[1:]:
            x = data[:, mask, :, fields.index(stage)]
            for region, layer in (
                ("all", slice(None)),
                ("first_two", slice(2)),
                ("last_two", slice(-2, None)),
            ):
                for key, cols in PARTS.items():
                    scores = x[:, :, :, layer, cols, :3].sum(axis=(-3, -2))
                    a, b, d = np.moveaxis(scores, -1, 0)
                    assert a.min() > 0 and d[:, :, 0].min() > 0
                    for j, k in enumerate(PLANS):
                        e = d[:, :, j]
                        baseline = d[:, :, 0]
                        pair = np.sqrt(e / baseline)
                        yield {
                            "opt": opt,
                            "window": window,
                            "phase": stage,
                            "blocks": region,
                            "role": key,
                            "mode": k,
                            "relative": np.median(np.sqrt(e / a[:, :, j])),
                            "norm_ratio": np.median(np.sqrt(b[:, :, j] / a[:, :, j])),
                            "vs_control": np.median(pair),
                            "closer": int((pair < 1).sum()),
                            "samples": pair.size,
                        }


def spikes(opt, steps, fields, values):
    data = values[:, :, :, fields.index("raw"), :, 16:24]
    assert data[..., 0].min() > 0
    for i, t in enumerate(steps):
        ratio = np.sqrt(data[:, i, ..., 1] / data[:, i, ..., 0])
        for j, k in enumerate(PLANS):
            x = ratio[:, j]
            yield {
                "opt": opt,
                "step": t,
                "mode": k,
                "observations": x.size,
                "over_1_10": int((x > 1.1).sum()),
                "peak": x.max(),
                "median": np.median(x),
            }


def effects(loss):
    return {
        "down": loss["down"] - loss["16"],
        "gate": loss["gate"] - loss["16"],
        "dx_joint": loss["both"] - loss["16"],
        "dx_interaction": loss["both"] - loss["gate"] - loss["down"] + loss["16"],
        "channels_given_short_dw": loss["all"] - loss["1"],
        "short_dw_given_channels": loss["all"] - loss["both"],
        "axes_interaction": loss["all"] - loss["both"] - loss["1"] + loss["16"],
    }


def report(root):
    rows = {k: [] for k in TABLES}
    for opt in OPTS:
        traces = []
        for s in SEEDS:
            r, groups = training(root, opt, s)
            rows["groups"].extend(groups)
            with patch.object(prior, "KEYS", KEYS):
                rows["clock"].extend(prior.clock(root, r))
            steps, fields, v = read(root, opt, s)
            traces.append(v)
            for readout in ("native", "common"):
                scores = {k: x[0] for k, x in r["final"][readout].items()}
                rows["effects"].append(
                    {"opt": opt, "seed": s, "readout": readout, **effects(scores)}
                )
            for k in KEYS:
                info = {"opt": opt, "seed": s, "mode": k}
                loss, acc = r["final"]["native"][k]
                common = r["final"]["common"][k][0]
                norm = np.array(r["history"][k])[:, 2]
                rows["seeds"].append(
                    {
                        **info,
                        "loss": loss,
                        "accuracy": acc,
                        "common": common,
                        "delta": loss - r["final"]["native"]["16"][0],
                        "common_delta": common - r["final"]["common"]["16"][0],
                        "mx_delta": loss - r["final"]["native"]["mx"][0],
                        "late": mean(c["scores"][k][0] for c in r["checks"][-3:]),
                        "median_norm": np.median(norm),
                        "p95_norm": np.quantile(norm, 0.95),
                        "max_norm": norm.max(),
                        "above_one": np.mean(norm > 1),
                        "peak_mib": r["setup"][k]["peak"] / 2**20,
                    }
                )
                for c in r["checks"]:
                    rows["curves"].append(
                        {
                            **info,
                            "step": c["step"],
                            "loss": c["scores"][k][0],
                            "accuracy": c["scores"][k][1],
                        }
                    )
        stack = np.stack(traces)
        rows["replay"].extend(replay(opt, steps, fields, stack))
        rows["spikes"].extend(spikes(opt, steps, fields, stack))
        for k in KEYS:
            seeds = [x for x in rows["seeds"] if (x["opt"], x["mode"]) == (opt, k)]
            times = [x for x in rows["groups"] if (x["opt"], x["span"]) == (opt, k)]
            clock = [x for x in rows["clock"] if (x["opt"], x["span"]) == (opt, k)]
            assert (
                len(seeds) == 3
                and len(times) == 12
                and len(clock) == (0 if k == "mx" else 3)
            )
            rows["summary"].append(
                {
                    "opt": opt,
                    "mode": k,
                    **{
                        c: mean(s[c] for s in seeds)
                        for c in (
                            "loss",
                            "accuracy",
                            "common",
                            "delta",
                            "common_delta",
                            "mx_delta",
                            "late",
                            "median_norm",
                            "p95_norm",
                            "above_one",
                        )
                    },
                    "paired_sd": stdev(s["delta"] for s in seeds),
                    "wins": sum(s["delta"] < 0 for s in seeds),
                    "max_norm": max(s["max_norm"] for s in seeds),
                    "peak_mib": max(s["peak_mib"] for s in seeds),
                    **{
                        c: median(t[c] for t in times)
                        for c in ("wall_ms", "fwd", "bwd", "optimizer")
                    },
                    "vs_mx": ratio([t["vs_mx"] for t in times]),
                    "vs_control": ratio([t["vs_16"] for t in times]),
                    "passed": sum(t["vs_mx"] >= 1.30 for t in times),
                    "time_delta": mean(t["delta"] for t in clock) if clock else "",
                }
            )
    for name, table in rows.items():
        write(root / (name + ".csv"), table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
