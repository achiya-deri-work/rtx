"""Audit the packed E128 single-step switches and summarize direction and scale."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .report_masked_e128 import OPTS, ROOT, SEEDS, verify, write

DEST = ROOT / "gradients"
ROLES = {"q": slice(12), "k": slice(12, 24), "v": slice(24, 36), "o": slice(36, 37)}
STEPS = (
    13,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    756,
    896,
    1024,
    1128,
    1221,
    1314,
    1407,
    1500,
)
PAIRS = (
    ("vo", "o_dx"),
    ("vo", "o_dw"),
    ("vo", "v_dw"),
    ("vo", "nv"),
    ("o_dx", "nv"),
    ("o_dw", "nv"),
    ("v_dw", "nv"),
)


def load(path, opt, seed):
    raw = (ROOT / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    verify(ref, opt, seed)
    with np.load(path, allow_pickle=False) as npz:
        m = json.loads(str(npz["metadata"]))
        data = npz["data"].astype(np.float64)
    assert m["log_sha256"] == sha256(raw).hexdigest()
    for key in (
        "init",
        "data",
        "validation",
        "device",
        "torch",
        "recipe",
        "opt",
        "seed",
    ):
        assert m[key] == ref[key]
    assert m["steps_sampled"] == list(STEPS) and m["pairs"] == list(map(list, PAIRS))
    assert m["flags"] == {
        "vo": [1, 1, 1],
        "o_dx": [1, 0, 0],
        "o_dw": [0, 1, 0],
        "v_dw": [0, 0, 1],
        "nv": [0, 0, 0],
    }
    assert m["fields"] == ["raw", "clipped", "update", "visible"] + (
        ["look"] if opt == "muon" else []
    ) + ["moment"]
    assert data.shape == (len(STEPS), 7, len(m["fields"]), 4, 37, 3)
    assert np.isfinite(data).all() and data.min() >= 0
    for step, log in zip(STEPS, m["logs"], strict=True):
        assert set(log) == set(m["flags"])
        assert log["nv"] == ref["history"]["B"][step - 1]
        assert all(
            v[:2] == log["nv"][:2] and np.isfinite(v).all() for v in log.values()
        )
    # Local dW cannot alter any other raw gradient. O dX cannot change
    # the incoming derivative or inputs of O in the final block.
    diff = data[:, :, 0, :, :, 2]
    assert not diff[:, 5, :, :36].any()
    assert not diff[:, 6, :, :24].any() and not diff[:, 6, :, 36].any()
    assert not diff[:, 4, -1, 36].any()
    assert not diff[:, 0, :, :24].any()
    for i, role in ((4, "v"), (5, "o"), (6, "v")):
        assert (diff[:, i, :, ROLES[role]].sum((1, 2)) > 0).all()
    for i in range(3):
        np.testing.assert_array_equal(data[:, i, ..., 1], data[:, i + 4, ..., 0])
        np.testing.assert_array_equal(data[:, 3, ..., 1], data[:, i + 4, ..., 1])
        np.testing.assert_array_equal(data[:, 3, ..., 0], data[:, i, ..., 0])
    return m, data


def metrics(rows):
    x, y, d = rows.sum((-3, -2)).T
    assert (x > 0).all() and (y > 0).all()
    length = np.sqrt(y / x)
    return {
        "rel_l2": np.median(np.sqrt(d / x)),
        "ratio": np.median(length),
        "cosine": np.median((x + y - d) / (2 * np.sqrt(x * y))),
        "ref_norm": np.median(np.sqrt(x)),
        "test_norm": np.median(np.sqrt(y)),
        "diff_norm": np.median(np.sqrt(d)),
        "direction_fraction": (
            1 - np.square(np.sqrt(x) - np.sqrt(y)).sum() / d.sum() if d.sum() else ""
        ),
    }


def training_norms(opt):
    series = [
        json.loads((ROOT / f"{opt}{s}.json").read_bytes())["history"] for s in SEEDS
    ]
    for arm, name in (("A", "mxfp8"), ("B", "nvfp4")):
        norms = np.array([a[arm] for a in series])[:, :, 2]
        assert norms.shape == (3, 1500) and np.isfinite(norms).all()
        for start, end in ((1, 12), (13, 64), (65, 383), (384, 1500)):
            n = norms[:, start - 1 : end]
            yield {
                "opt": opt,
                "format": name,
                "first": start,
                "last": end,
                "observations": n.size,
                "clipped": (n + 1e-6 > 1).sum(),
                "median": np.median(n),
                "p99": np.quantile(n, 0.99),
                "peak": n.max(),
            }


def by_seed(opt, seed, data, fields):
    for i, (ref, test) in enumerate(PAIRS[:4]):
        for b in range(4):
            early = data[:6, i, 0, b, 24:36]
            ratios = np.sqrt(early[..., 1] / early[..., 0])
            late = data[10:, i, :, b : b + 1]
            row = {
                "opt": opt,
                "seed": seed,
                "ref": ref,
                "test": test,
                "block": b + 1,
                "early_heads": ratios.size,
                "over_110": (ratios > 1.10).sum(),
                "max_ratio": ratios.max(),
            }
            for role in ("v", "o"):
                for stage in ("raw", "look", "update"):
                    row[f"{role}_{stage}"] = (
                        metrics(late[:, fields.index(stage), :, ROLES[role]])["rel_l2"]
                        if stage in fields
                        else ""
                    )
            yield row


def summarize(src=DEST, out=DEST):
    stages, spikes, timeline, controls = [], [], [], []
    seeds, norms = [], []
    sources = set()
    for opt in OPTS:
        samples = []
        for seed in SEEDS:
            meta, data = load(src / f"{opt}{seed}.npz", opt, seed)
            samples.append(data)
            seeds.extend(by_seed(opt, seed, data, meta["fields"]))
            sources.add(meta["source"])
            for step, log in zip(STEPS, meta["logs"], strict=True):
                controls.append(
                    {
                        "opt": opt,
                        "seed": seed,
                        "step": step,
                        **{k: v[2] for k, v in log.items()},
                    }
                )
        norms.extend(training_norms(opt))
        arr = np.stack(samples)
        for i, (ref, test) in enumerate(PAIRS):
            pair = {"opt": opt, "ref": ref, "test": test}
            for j, step in enumerate(STEPS):
                v = arr[:, j, i, 0, :, 24:36]
                ratios = np.sqrt(v[..., 1] / v[..., 0])
                spikes.append(
                    {
                        **pair,
                        "step": step,
                        "total": ratios.size,
                        "over_110": (ratios > 1.10).sum(),
                        "max_ratio": ratios.max(),
                        **metrics(v),
                    }
                )
                if i == 3:
                    for f, stage in enumerate(meta["fields"]):
                        for role in ("v", "o"):
                            timeline.append(
                                {
                                    **pair,
                                    "step": step,
                                    "role": role,
                                    "stage": stage,
                                    **metrics(arr[:, j, i, f, :, ROLES[role]]),
                                }
                            )
            late = arr[:, np.array(STEPS) >= 384, i]
            for f, stage in enumerate(meta["fields"]):
                for role, cols in ROLES.items():
                    sub = late[:, :, f, :, cols, :]
                    for b in range(5 if i == 3 else 1):
                        z = sub if b == 0 else sub[:, :, b - 1 : b]
                        z = z.reshape(-1, *z.shape[2:])
                        stages.append(
                            {
                                **pair,
                                "stage": stage,
                                "role": role,
                                "block": b or "all",
                                "observations": len(z),
                                **metrics(z),
                            }
                        )
    assert len(sources) == 1
    template = Path(__file__).with_name("e128_vo.html").read_text()
    chart = json.dumps(
        [stages, spikes, seeds], default=int, allow_nan=False, separators=(",", ":")
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(template.replace("__DATA__", chart))
    for name, rows in (
        ("stages", stages),
        ("spikes", spikes),
        ("timeline", timeline),
        ("global_norms", controls),
        ("seeds", seeds),
        ("training_norms", norms),
    ):
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, nargs="?", default=DEST)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    summarize(args.src, args.out)
