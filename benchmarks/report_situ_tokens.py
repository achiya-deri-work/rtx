"""Verify controls, replay energy and matched update measurements for token transforms."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import report_situ_angle as angle
from . import report_situ_spectrum as prior
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ratio

DEFAULT = prior.DEFAULT.parent / "tokens"
KEYS = ("mx", "16", "8", "4", "2", "1")
TABLES = ("summary", "seeds", "groups", "replay", "curves", "clock")


def load(root, opt, seed):
    f = root / f"tokens_{opt}{seed}.json"
    r = json.loads(f.read_bytes())
    angle.sources(r, "masked_situ_tokens.py")
    original = angle.trace.phase.load_pair(angle.trace.phase.DEFAULT, opt, seed)["nn"][
        1
    ]
    for k in (
        "seed",
        "opt",
        "init",
        "data",
        "device",
        "torch",
        "validation",
        "archive",
        "extra",
    ):
        assert r[k] == original[k]
    prev = json.loads((angle.DEFAULT / f"training_{opt}{seed}.json").read_bytes())
    assert r["final"]["rng"] == prev["final"]["rng"]
    for k, v in (("mx", "A"), ("16", "B")):
        assert r["history"][k] == original["history"][v]
        assert r["final"]["native"][k] == original["final"][v][v]["extra"]
        assert r["final"]["common"][k] == original["final"][v]["A"]["extra"]
        for check in r["checks"]:
            assert (
                check["scores"][k]
                == original["records"][(check["step"] - 12) // 93]["native"][v]
            )
    assert [c["step"] for c in r["checks"]] == [12, 384, 756, 1128, 1500]
    assert len(r["rows"]) == 16 * len(KEYS)
    assert set(r["history"]) == set(KEYS)
    for k in KEYS:
        arr = np.asarray(r["history"][k])
        assert arr.shape == (1500, 3) and np.isfinite(arr).all() and arr[:, 2].min() > 0
        if k != "mx":
            assert r["counts"][k] == dict.fromkeys(("dy", "x", "z", "gate"), 54)
            assert r["history"][k][0][:2] == r["history"]["16"][0][:2]
        for loss, acc in [r["final"][v][k] for v in ("native", "common")] + [
            c["scores"][k] for c in r["checks"]
        ]:
            assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
    return r


def groups(r):
    opt, seed = r["opt"], r["seed"]
    for g in range(4):
        rows = [v for v in r["rows"] if v["group"] == g]
        assert [v["key"] for v in rows] == angle.order(
            KEYS, g, (OPTS.index(opt) + seed) % 2
        )
        times = {}
        for k in KEYS:
            vals = [v for v in rows if v["key"] == k]
            assert [v["step"] for v in vals] == [
                12 + (4 * g + j) * 93 for j in range(1, 5)
            ]
            times[k] = [median(v[col] for v in vals) for col in ("wall_ms", "gpu_ms")]
            assert all(np.isfinite(t) and t > 0 for t in times[k])
        for k, (w, gpu) in times.items():
            for base in KEYS[:2]:
                if KEYS.index(k) > KEYS.index(base):
                    assert (
                        r["pairs"][base + "_to_" + k]["groups"][g] == times[base][0] / w
                    )
            yield {
                "opt": opt,
                "seed": seed,
                "group": g,
                "span": k,
                "wall_ms": w,
                "gpu_ms": gpu,
                "vs_mx": times["mx"][0] / w,
                "vs_16": times["16"][0] / w,
                "gpu_vs_16": times["16"][1] / gpu,
            }


def budgets(r):
    times = list(groups(r))
    steps = {}
    for k in KEYS[1:]:
        relative = ratio([v["vs_mx"] for v in times if v["span"] == k])
        steps[k] = 12 + ceil(1488 / relative)
        assert 12 < steps[k] <= 1500
    return steps


def clock(root, r):
    opt, seed = r["opt"], r["seed"]
    log = json.loads((root / f"clock_{opt}{seed}.json").read_bytes())
    assert log["archive"] == angle.digest(root / f"tokens_{opt}{seed}.json")
    assert log["source"] == angle.digest(
        Path(__file__).with_name("clock_situ_tokens.py")
    )
    assert log["steps"] == budgets(r)
    assert log["scores"]["1500"] == r["final"]["native"]["mx"]
    max_step = max(log["steps"].values())
    for k, t in log["steps"].items():
        loss, acc = log["scores"][str(t)]
        assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        x, y = r["final"]["native"][k]
        yield {
            "opt": opt,
            "seed": seed,
            "span": k,
            "mx_step": t,
            "mx_loss": loss,
            "mx_acc": acc,
            "delta": x - loss,
            "acc_pp": 100 * (y - acc),
            "slowest_step": max_step,
            "delta_slowest": x - log["scores"][str(max_step)][0],
        }


def read(root, opt, seed):
    path = root / f"tokens_{opt}{seed}.npz"
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(f["metadata"].item())
        x = f["data"].astype(float)
    angle.sources(m, "trace_situ_tokens.py")
    assert m["seed"] == seed and m["opt"] == opt and tuple(m["keys"]) == KEYS[1:]
    assert m["run"] == angle.digest(path.with_suffix(".json"))
    old, ref, _, _ = prior.read(prior.DEFAULT, opt, seed)
    for k in ("fields", "steps", "cuts"):
        assert m[k] == old[k]
    assert x.shape == (16, 5, len(m["fields"]), 4, 18, 8)
    assert np.isfinite(x).all() and x.min() >= 0
    for k in range(5):
        np.testing.assert_allclose(
            x[:, k, :, 0], ref[:, 0, :, 0], rtol=1e-5, atol=1e-24
        )
    np.testing.assert_allclose(x[:, 0], ref[:, 0, :, :4], rtol=1e-5, atol=1e-24)
    return m, x


def replay(opt, entries):
    x = np.concatenate([e[-11:] for _, e in entries])
    m = entries[0][0]
    spans = m["keys"]
    scopes = {
        "all": slice(None),
        "gate": slice(0, None, 3),
        "up": slice(1, None, 3),
        "down": slice(2, None, 3),
        "first_two": slice(0, 6),
        "last_two": slice(12, None),
    }
    for role, sel in scopes.items():
        a = x[:, :, :, :, sel].sum(-2)
        for i, name in enumerate(m["fields"]):
            ref, native, diff, local = np.moveaxis(a[:, :, i].sum(-1), -1, 0)
            rel = np.sqrt(diff / ref)
            tail = a[:, :, i, 2, m["cuts"].index(128) :].sum(-1)
            for j, k in enumerate(spans):
                yield {
                    "opt": opt,
                    "scope": role,
                    "stage": name,
                    "span": k,
                    "relative": np.median(rel[:, j]),
                    "ratio": np.median(np.sqrt(native[:, j] / ref[:, j])),
                    "cosine": np.median(
                        (ref[:, j] + native[:, j] - diff[:, j])
                        / (2 * np.sqrt(ref[:, j] * native[:, j]))
                    ),
                    "local_vs_16": np.median(np.sqrt(local[:, j] / local[:, 0])),
                    "tail_vs_16": np.median(np.sqrt(tail[:, j] / tail[:, 0])),
                    "wins": int((diff[:, j] < diff[:, 0]).sum()),
                }


def report(root):
    rows = {k: [] for k in TABLES}
    for opt in OPTS:
        entries = []
        for seed in SEEDS:
            r = load(root, opt, seed)
            entries.append(read(root, opt, seed))
            rows["groups"].extend(groups(r))
            rows["clock"].extend(clock(root, r))
            for k in KEYS:
                pair = {"opt": opt, "seed": seed, "span": k}
                native, common = (r["final"][v] for v in ("native", "common"))
                norms = np.asarray(r["history"][k])[:, 2]
                rows["seeds"].append(
                    {
                        **pair,
                        "loss": native[k][0],
                        "accuracy": native[k][1],
                        "common": common[k][0],
                        "delta": native[k][0] - native["16"][0],
                        "common_delta": common[k][0] - common["16"][0],
                        "held_delta": r["checks"][-1]["scores"][k][0]
                        - r["checks"][-1]["scores"]["16"][0],
                        "grad_median": median(norms),
                        "grad_p95": np.quantile(norms, 0.95),
                        "grad_max": max(norms),
                        "peak_mib": r["setup"][k]["peak"] / 2**20,
                    }
                )
                for c in r["checks"]:
                    loss, acc = c["scores"][k]
                    rows["curves"].append(
                        {**pair, "step": c["step"], "loss": loss, "accuracy": acc}
                    )
        rows["replay"].extend(replay(opt, entries))
        for k in KEYS:
            samples = [v for v in rows["seeds"] if v["opt"] == opt and v["span"] == k]
            times = [v for v in rows["groups"] if v["opt"] == opt and v["span"] == k]
            assert len(samples) == 3 and len(times) == 12
            rows["summary"].append(
                {
                    "opt": opt,
                    "span": k,
                    **{
                        f: mean(v[f] for v in samples)
                        for f in (
                            "loss",
                            "accuracy",
                            "common",
                            "delta",
                            "common_delta",
                            "held_delta",
                        )
                    },
                    "wins": sum(v["delta"] < 0 for v in samples),
                    "common_wins": sum(v["common_delta"] < 0 for v in samples),
                    "peak_mib": max(v["peak_mib"] for v in samples),
                    **{
                        f: ratio([v[f] for v in times])
                        for f in ("vs_mx", "vs_16", "gpu_vs_16")
                    },
                    "faster": sum(v["vs_16"] > 1 for v in times),
                }
            )
    for name, data in rows.items():
        write(root / (name + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
