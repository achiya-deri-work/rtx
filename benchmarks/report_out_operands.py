"""Check matched O dX substitutions and attribute V-head norm growth."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np

from benchmarks.archive_sources import same_revision

from . import report_gradient_paths as paths
from . import report_situ_angle as parent
from .report_e32_masked import OPTS, SEEDS, write

DEFAULT = paths.DEFAULT.parent / "output"
MODES = ("nn", "decoded", "dy", "weight", "both")
TIMED = ("mx", "nn", "full", "early")
MEAN = ("nn", "batch", "seq", "chunk", "target")
TABLES = (
    "spikes.csv",
    "disagreement.csv",
    "mean_spikes.csv",
    "mean_disagreement.csv",
    "training.csv",
    "timing.csv",
    "summary.csv",
    "bias.csv",
)
ROOT = Path(__file__).resolve().parents[1]


def check(sources):
    for filename, digest in sources.items():
        p = (
            ROOT
            / (
                "rtx"
                if filename == "experimental_direct_projection.py"
                else "benchmarks"
            )
            / filename
        )
        assert same_revision(filename, digest, sha256(p.read_bytes()).hexdigest()), (
            filename
        )


def read(root, opt, seed, prefix="operands", modes=MODES):
    old, prior = paths.read(paths.DEFAULT, opt, seed)
    with np.load(root / f"{prefix}_{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    assert all(
        meta[k] == old[k]
        for k in (
            "opt",
            "seed",
            "init",
            "data",
            "device",
            "torch",
            "archive",
            "steps",
            "fields",
        )
    )
    assert tuple(meta["modes"]) == modes
    check(meta["source"])
    assert (
        data.shape == (25, len(modes), 2, 6, 28, 6)
        and np.isfinite(data).all()
        and data.min() >= 0
    )
    np.testing.assert_array_equal(data[:, 0], prior[:, 1, 0])
    assert (data[..., 0] == data[:, :1, ..., 0]).all()
    # Last O weight and SiTU weights see the same raw gradients as native.
    assert (data[:, :, 0, -1, 24:] == data[:, :1, 0, -1, 24:]).all()
    return np.asarray(meta["steps"]), np.concatenate((data, prior[:, 1, 2:3]), axis=1)


def spikes(opt, steps, data, modes):
    raw = data[:, steps <= 64][:, :, :, 0, :, 16:24, :3].transpose(0, 1, 3, 4, 2, 5)
    assert raw.shape[:4] == (len(SEEDS), 10, 6, 8)
    ratios = np.sqrt(raw[..., 1] / raw[..., 0])
    for i, seed in enumerate((*SEEDS, "pooled")):
        s = slice(i, i + 1) if seed != "pooled" else slice(None)
        selected = ratios[s, ..., 0] > 1.10
        stats = raw[s][selected].sum(0)
        for j, k in enumerate((*modes, "mx_dx")):
            crossed = ratios[s, ..., j] > 1.10
            a, b, e = stats[j]
            yield {
                "opt": opt,
                "seed": seed,
                "mode": k,
                "count": selected.size,
                "flagged": int(selected.sum()),
                "remaining": int(crossed[selected].sum()),
                "new": int(crossed[~selected].sum()),
                "norm_ratio": np.sqrt(b / a),
                "max_ratio": ratios[s, ..., j].max(),
                "error_fraction": e / stats[0, 2],
            }


def attributes(opt, steps, data, modes):
    for window, mask in (("early", steps <= 64), ("late", steps >= 384)):
        for i, f in enumerate(("raw", "update")):
            for role, s in (
                ("all", slice(None)),
                ("v", slice(16, 24)),
                ("o", slice(24, 25)),
                ("situ", slice(25, 28)),
            ):
                x = data[:, mask][:, :, :, i, :, s, :3].sum((3, 4))
                err = np.sqrt(x[..., 2] / x[..., 0])
                norm = np.sqrt(x[..., 1] / x[..., 0])
                for j, k in enumerate((*modes, "mx_dx")):
                    yield {
                        "opt": opt,
                        "mode": k,
                        "window": window,
                        "field": f,
                        "role": role,
                        "relative": np.median(err[..., j]),
                        "ratio": np.median(norm[..., j]),
                        "improved": int((err[..., j] < err[..., 0]).sum()),
                        "samples": err[..., j].size,
                    }


def collect(root, prefix="operands", modes=MODES):
    cases, values = [], []
    for opt in OPTS:
        records = [read(root, opt, s, prefix, modes) for s in SEEDS]
        steps = records[0][0]
        assert all(np.array_equal(steps, t) for t, _ in records)
        data = np.stack([x for _, x in records])
        cases.extend(spikes(opt, steps, data, modes))
        values.extend(attributes(opt, steps, data, modes))
    return cases, values


def training(root, opt, seed):
    path = parent.DEFAULT / f"training_{opt}{seed}.json"
    run = json.loads((root / f"target_{opt}{seed}.json").read_bytes())
    control = json.loads(path.read_bytes())
    assert run["archive"] == parent.digest(path)
    assert run["mode"] == "target" and run["opt"] == opt and run["seed"] == seed
    check(run["source"])
    assert run["final"]["rng"] == control["final"]["rng"]
    assert [x["step"] for x in run["checks"]] == [64, 432, 788, 1144, 1500]
    assert run["checks"][0]["scores"]["full"] == run["checks"][0]["scores"]["early"]
    assert run["history"]["full"][:64] == run["history"]["early"][:64]
    assert run["history"]["full"][64] != run["history"]["early"][64]
    for k in ("nn", "mx"):
        assert run["history"][k] == control["history"][k]
        assert run["checks"][-1]["scores"][k] == control["checks"][-1]["scores"][k]
        for field in ("native", "common"):
            assert run["final"][field][k] == control["final"][field][k]
    scores = []
    for k in TIMED:
        log = np.asarray(run["history"][k])
        assert log.shape == (1500, 3) and np.isfinite(log).all()
        assert (log[:, 2] > 0).all()
        if k != "mx":
            assert list(log[0, :2]) == run["history"]["nn"][0][:2]
        f = run["final"]
        loss, acc = f["native"][k]
        common = f["common"][k][0]
        assert np.isfinite(common) and np.isfinite(loss) and 0 <= acc <= 1
        scores.append(
            {
                "opt": opt,
                "seed": seed,
                "mode": k,
                "native": loss,
                "accuracy": acc,
                "common": common,
                "native_delta": loss - f["native"]["nn"][0],
                "common_delta": common - f["common"]["nn"][0],
                "held": run["checks"][-1]["scores"][k][0],
                "held64": run["checks"][0]["scores"][k][0],
                "median_norm": np.median(log[:, 2]),
                "peak_norm": np.max(log[:, 2]),
                "peak_bytes": run["setup"][k]["peak"],
            }
        )
    assert len(run["rows"]) == 64
    times = []
    for i in range(4):
        rows = [r for r in run["rows"] if r["group"] == i]
        assert [r["key"] for r in rows] == parent.order(
            TIMED, i, (seed + OPTS.index(opt)) % 2
        )
        centers = {}
        for k in TIMED:
            selected = [r for r in rows if r["key"] == k]
            assert [r["step"] for r in selected] == [
                76 + 89 * (4 * i + j) for j in range(1, 5)
            ]
            centers[k] = median(r["wall_ms"] for r in selected)
            assert np.isfinite(centers[k]) and centers[k] > 0
        for k in TIMED:
            speed = centers["mx"] / centers[k]
            if k != "mx":
                assert speed == run["pairs"]["mx_to_" + k]["groups"][i]
            times.append(
                {
                    "opt": opt,
                    "seed": seed,
                    "group": i,
                    "mode": k,
                    "ms": centers[k],
                    "vs_mx": speed,
                    "vs_nn": centers["nn"] / centers[k],
                }
            )
    return scores, times


def summary(scores, times):
    for opt in OPTS:
        for k in TIMED:
            rows = [r for r in scores if r["opt"] == opt and r["mode"] == k]
            groups = [r for r in times if r["opt"] == opt and r["mode"] == k]
            assert len(rows) == 3 and len(groups) == 12
            yield {
                "opt": opt,
                "mode": k,
                **{
                    name: mean(r[name] for r in rows)
                    for name in (
                        "native",
                        "accuracy",
                        "common",
                        "native_delta",
                        "common_delta",
                        "held",
                        "held64",
                    )
                },
                "wins": sum(r["native_delta"] < 0 for r in rows),
                "peak_mib": median(r["peak_bytes"] for r in rows) / 2**20,
                **{
                    name: parent.ratio([r[name] for r in groups])
                    for name in ("vs_mx", "vs_nn")
                },
            }


def bias(root, opt, seed):
    raw = json.loads((root / f"bias_{opt}{seed}.json").read_bytes())
    assert raw["archive"] == parent.digest(root / f"operands_{opt}{seed}.npz")
    assert raw["opt"] == opt and raw["seed"] == seed
    check(raw["source"])
    a = np.array(raw["rows"])
    assert a.shape == (25, 6, 4, 5) and np.isfinite(a).all() and a.min() >= 0
    steps = np.asarray(raw["steps"])
    assert np.array_equal(steps, read(root, opt, seed)[0])
    for t, blocks in zip(steps, a, strict=True):
        for i, x in enumerate(blocks, 1):
            signal, payload, rounding, error = x
            assert signal[0] > 0 and error[0] > 0 and error[1] > 0
            assert error[2] <= 16.001 * error[1]
            yield {
                "opt": opt,
                "seed": seed,
                "step": int(t),
                "block": i,
                "token_error": np.sqrt(error[0] / signal[0]),
                "sum_error": np.sqrt(error[1] / signal[1]),
                "gain": np.sqrt((error[1] / signal[1]) / (error[0] / signal[0])),
                "signal_coherence": signal[1] / signal[0],
                "error_coherence": error[1] / error[0],
                "shared_fraction": error[2] / (16 * error[1]),
                "payload_fraction": payload[1] / error[1],
                "rounding_fraction": rounding[1] / error[1],
                "masked_fraction": error[3] / error[1],
                "other_fraction": error[4] / error[1],
            }


def report(root):
    cases, values = collect(root)
    corrected, after = collect(root, "mean", MEAN)
    bias_rows = []
    scores, times = [], []
    for opt in OPTS:
        for seed in SEEDS:
            bias_rows.extend(bias(root, opt, seed))
            rows, groups = training(root, opt, seed)
            scores.extend(rows)
            times.extend(groups)
    for name, rows in zip(
        TABLES,
        (
            cases,
            values,
            corrected,
            after,
            scores,
            times,
            summary(scores, times),
            bias_rows,
        ),
        strict=True,
    ):
        write(root / name, list(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=DEFAULT)
    report(p.parse_args().root)
