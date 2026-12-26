"""Rebuild the D512 direction study CPU tables and cross-check archived controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import report_gradient_paths as paths
from . import report_masked_gradient_trace as trace
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ratio

DEFAULT = trace.DEFAULT.parent / "angle"
MAIN = ("mx", "nn", "nearest", "four_near", "pair", "pair_near", "shift_near")
MIX = ("nearest", "mlp", "attention", "pair_near")
TABLES = (
    "local.csv",
    "seeds.csv",
    "summary.csv",
    "replay.csv",
    "layers.csv",
    "timing.csv",
    "spikes.csv",
    "early.csv",
)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def sources(record, name):
    assert name in record["source"]
    for filename, h in record["source"].items():
        p = Path(__file__).with_name(filename)
        if filename == "experimental_dense_inductor.py":
            root = p.parent.parent
            p = root / "rtx" / filename
            # Before the zero-aware projection pass, the archived runs used
            # this exact source. Keep verifying the bytes they actually ran.
            if h == "be028aad46e299c89d987c1718d230dfedaedc076d5a9ad8fa68f430f4ec43be":
                p = (
                    root
                    / "docs/nvfp4_goal/masked_dense/refresh/rounding"
                    / f"{filename}.txt"
                )
        assert h == digest(p), filename


def screen(root, opt, seed, run):
    rec = json.loads((root / f"screen_{opt}{seed}.json").read_bytes())
    sources(rec, "screen_situ_angle.py")
    assert all(rec[k] == run[k] for k in ("data", "init", "device", "seed", "opt"))
    orig = json.loads((DEFAULT.parent / f"down/local_{opt}{seed}.json").read_bytes())
    for x, y in zip(rec["rows"], orig["rows"], strict=True):
        assert all(x[k] == y[k] for k in ("step", "block", "loss"))
    return [r["variants"] for r in rec["rows"] if r["step"]]


def local_stats(opt, samples):
    assert len(samples) == 72

    def select(k):
        a = np.array([s[k] for s in samples])
        assert a.shape == (72, 3, 3) and np.isfinite(a).all()
        return a

    control = select("nn")
    for k in samples[0]:
        x = select(k)
        for j, role in enumerate(("dx", "gate_up", "down")):
            gain = 1 - x[:, j, 1] / control[:, j, 1]
            yield {
                "opt": opt,
                "mode": k,
                "role": role,
                "relative_l2": np.median(x[:, j, 0]),
                "one_minus_cos": np.median(x[:, j, 1]),
                "norm_ratio": np.median(x[:, j, 2]),
                "median_reduction": np.median(gain),
                "wins": int((gain > 0).sum()),
            }


def order(keys, g, reverse):
    sequence = keys[::-1] if bool(reverse) ^ (g in (1, 2)) else keys
    return list(sequence + sequence[::-1] * 2 + sequence)


def times(run, keys, opt, seed, repeats):
    assert [r["step"] for r in run["checks"]] == [
        12 + 4 * i * repeats for i in range(5)
    ]
    assert len(run["rows"]) == 16 * len(keys)
    for group in range(4):
        rows = [r for r in run["rows"] if r["group"] == group]
        assert [r["key"] for r in rows] == order(
            keys, group, (OPTS.index(opt) + seed) % 2
        )

        def center(k, rows=rows):
            return median(r["wall_ms"] for r in rows if r["key"] == k)

        for k in keys:
            ms = center(k)
            assert ms > 0 and np.isfinite(ms)
            if k != keys[0]:
                assert (
                    run["pairs"][f"{keys[0]}_to_{k}"]["groups"][group]
                    == center(keys[0]) / ms
                )
            yield {
                "opt": opt,
                "seed": seed,
                "repeats": repeats,
                "group": group,
                "mode": k,
                "wall_ms": ms,
                "base": keys[0],
                "speed": center(keys[0]) / ms,
                "vs_nearest": center("nearest") / ms,
            }


def learning(root, opt, seed, run):
    prior = trace.phase.load_pair(trace.phase.DEFAULT, opt, seed)["nn"][1]
    nearest = json.loads(
        (DEFAULT.parent / f"streams/{opt}{seed}_nearest.json").read_bytes()
    )
    sources(run, "masked_situ_angle.py")
    for field in (
        "seed",
        "opt",
        "device",
        "torch",
        "extra",
        "data",
        "validation",
        "init",
        "archive",
    ):
        assert run[field] == prior[field]
    assert run["final"]["rng"] == nearest["rng"]
    assert run["final"]["native"]["nearest"] == nearest["additional"]["native"]
    assert run["history"]["nearest"] == nearest["history"]
    for k, v in (("nn", "B"), ("mx", "A")):
        assert run["history"][k] == prior["history"][v]
        assert run["final"]["native"][k] == prior["final"][v][v]["extra"]
    mixed = json.loads((root / f"isolated_{opt}{seed}.json").read_bytes())
    assert mixed["source"] == digest(Path(__file__).with_name("isolate_situ_angle.py"))
    assert mixed["archive"] == digest(root / f"training_{opt}{seed}.json")
    for k in MIX:
        mlp = int(k in ("mlp", "pair_near"))
        attn = int(k in ("attention", "pair_near"))
        assert mixed["counts"][k] == {
            f"gate{mlp}": 54,
            f"dy{mlp}": 54,
            f"attn{attn}": 108,
        }
        if k in MAIN:
            assert mixed["history"][k] == run["history"][k][:524]
    for k in (*MAIN, *MIX[1:3]):
        group = run if k in MAIN else mixed
        log = np.asarray(group["history"][k])
        assert log.shape == (1500, 3) and np.isfinite(log).all()
        if k != "mx":
            assert list(log[0, :2]) == run["history"]["nn"][0][:2]
        if k in MAIN:
            native, common = (run["final"][f][k] for f in ("native", "common"))
            held = run["checks"][-1]["scores"][k]
        else:
            native, common, held = (
                mixed["final"][k][f] for f in ("native", "common", "held")
            )
        for loss, acc in (native, common, held):
            assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        yield {
            "opt": opt,
            "mode": k,
            "seed": seed,
            "native": native[0],
            "accuracy": native[1],
            "common": common[0],
            "held": held[0],
            "delta_nn": native[0] - run["final"]["native"]["nn"][0],
            "delta_near": native[0] - run["final"]["native"]["nearest"][0],
            "norm": median(log[:, 2]),
            "p95": np.quantile(log[:, 2], 0.95),
            "max": max(log[:, 2]),
            "peak_bytes": group["setup"][k]["peak"],
        }


def summarize(opt, scores, timing):
    for k in (*MAIN, *MIX[1:3]):
        rows = [r for r in scores if r["opt"] == opt and r["mode"] == k]
        assert len(rows) == 3
        groups = [
            r
            for r in timing
            if r["opt"] == opt
            and r["mode"] == k
            and r["repeats"] == (93 if k in MAIN else 32)
        ]
        assert len(groups) == 12
        yield {
            "opt": opt,
            "mode": k,
            **{
                field: mean(r[field] for r in rows)
                for field in (
                    "native",
                    "accuracy",
                    "common",
                    "held",
                    "delta_nn",
                    "delta_near",
                )
            },
            "wins_nn": sum(r["delta_nn"] < 0 for r in rows),
            "wins_near": sum(r["delta_near"] < 0 for r in rows),
            "vs_nearest": ratio([g["vs_nearest"] for g in groups]),
            "vs_mx": ratio([g["speed"] for g in groups]) if k in MAIN else "",
        }


def layers(root, opt, run):
    rec = json.loads((root / f"layer_{opt}.json").read_bytes())
    sources(rec, "verify_situ_angle.py")
    assert rec["device"] == run["device"] and rec["torch"] == run["torch"]
    assert rec["plan"] == digest(trace.phase.ROOT / "d512/plans.json")
    assert len(rec["checks"]) == 3
    for sample in rec["checks"]:
        assert len({sample[k][0] for k in MAIN[1:]}) == 1
        assert max(max(v) for v in sample.values()) < 0.5
    for i in range(4):
        group = [r for r in rec["rows"] if r[0] == i]
        assert [r[1] for r in group] == order(MAIN, i, opt == "muon")

        def center(k, j, group=group):
            return median(v[j] for _, key, v in group if key == k)

        for k in MAIN:
            row = {"opt": opt, "mode": k, "group": i}
            for j, name in enumerate(("fwd", "bwd", "total")):
                ms = center(k, j)
                row[name + "_ms"] = ms
                row[name] = center("mx", j) / ms
                if k != "mx":
                    assert row[name] == rec["ratios"][k][name][i]
            yield row


def load(root, opt, seed):
    original, ref = trace.read(trace.DEFAULT, opt, seed)
    with np.load(root / f"trace_{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["meta"].item())
        data = f["x"].astype(np.float64)
    sources(meta, "trace_situ_angle.py")
    assert meta["run"] == digest(root / f"isolated_{opt}{seed}.json")
    for k in ("steps", "fields", "metrics", "opt", "seed"):
        assert meta[k] == original[k]
    assert tuple(meta["modes"]) == ("nn", *MIX)
    assert data.shape == ref.shape and np.isfinite(data).all() and data.min() >= 0
    assert np.array_equal(data[:, 0], ref[:, 0])
    assert (data[..., 0] == data[:, :1, ..., 0]).all()
    assert not data[:, :, 0, :, :, 2].any()
    return meta, data


def replay(opt, meta, arrays):
    steps = np.array(meta["steps"])
    data = np.concatenate([a[steps >= 384] for a in arrays])
    assert len(data) == 33
    for i, field in enumerate(meta["fields"]):
        if field in ("weight", "visible", "clip"):
            continue
        for name, s in (
            ("all", slice(None)),
            ("v", slice(16, 24)),
            ("o", slice(24, 25)),
            ("situ", slice(25, 28)),
        ):
            x = data[:, :, i, :, s, :3].sum((2, 3))
            norms, err, cos = trace.ratios(x)
            totals = data[:, :, i, :, :, 2].sum((2, 3))
            for j, k in enumerate(meta["modes"]):
                yield {
                    "opt": opt,
                    "field": field,
                    "role": name,
                    "mode": k,
                    "relative_l2": np.median(err[:, j]),
                    "cos": np.median(cos[:, j]),
                    "norm_ratio": np.median(norms[:, j]),
                    "share": np.mean(x[:, j, 2] / totals[:, j]),
                    "reduction_nn": np.median(1 - err[:, j] / err[:, 0]),
                    "reduction_near": np.median(1 - err[:, j] / err[:, 1]),
                    "wins_nn": int((err[:, j] < err[:, 0]).sum()),
                    "wins_near": int((err[:, j] < err[:, 1]).sum()),
                }


def spikes(opt, arrays):
    # Select once from the full NVFP4 backward and keep the same heads across
    # interventions. The factorial holds every local weight derivative NVFP4.
    rows = [paths.read(paths.DEFAULT, opt, s) for s in SEEDS]
    early = np.array(rows[0][0]["steps"]) <= 64
    raw = np.stack([x[early, 1, :, 0, :, 16:24, :3] for _, x in rows]).transpose(
        0, 1, 3, 4, 2, 5
    )
    modified = np.stack([x[early, :, 1, :, 16:24, :3] for x in arrays]).transpose(
        0, 1, 3, 4, 2, 5
    )
    np.testing.assert_array_equal(raw[..., 0, :], modified[..., 0, :])
    for i, seed in enumerate((*SEEDS, "pooled")):
        subset = slice(i, i + 1) if seed != "pooled" else slice(None)
        base = raw[subset, ..., 0, :]
        flagged = base[..., 1] > 1.1**2 * base[..., 0]
        assert flagged.any()
        selected = raw[subset][flagged].sum(0)
        shares = paths.shapley(selected[:, 2]) / selected[0, 2]
        for label, names, data in (
            ("dx", paths.NAMES, raw),
            ("packing", ("nn", *MIX), modified),
        ):
            observed = data[subset]
            for j, k in enumerate(names):
                sample = observed[..., j, :]
                flagged_after = sample[..., 1] > 1.1**2 * sample[..., 0]
                a, b, e = sample[flagged].sum(0)
                yield {
                    "opt": opt,
                    "seed": seed,
                    "study": label,
                    "mode": k,
                    "count": flagged.size,
                    "flagged": int(flagged.sum()),
                    "remaining": int(flagged_after[flagged].sum()),
                    "new": int(flagged_after[~flagged].sum()),
                    "norm_ratio": np.sqrt(b / a),
                    "frac_sq_error": e / selected[0, 2],
                    "shapley_share": shares[{1: 0, 2: 1, 4: 2}[j]]
                    if label == "dx" and j in (1, 2, 4)
                    else "",
                }


def early_learning(root, opt, seed, run):
    rec = json.loads((root / f"early_{opt}{seed}.json").read_bytes())
    sources(rec, "masked_early_out_dx.py")
    assert rec["archive"] == digest(root / f"training_{opt}{seed}.json")
    assert (
        rec["rng"] == run["final"]["rng"]
        and rec["cut"] == 64
        and rec["opt"] == opt
        and rec["seed"] == seed
    )
    assert len(rec["history"]) == 1500 and np.isfinite(rec["history"]).all()
    assert rec["history"][0][:2] == run["history"]["nn"][0][:2]
    base = trace.phase.load_pair(trace.phase.DEFAULT, opt, seed)["nn"][1]
    assert [r[0] for r in rec["checks"]] == [64, *range(105, 1501, 93)]
    final = run["final"]
    return {
        "opt": opt,
        "seed": seed,
        "delta64": rec["checks"][0][1][0] - rec["control"][0],
        "native": rec["native"][0],
        "delta_native": rec["native"][0] - final["native"]["nn"][0],
        "accuracy": rec["native"][1],
        "delta_acc": rec["native"][1] - final["native"]["nn"][1],
        "common": rec["common"][0],
        "delta_common": rec["common"][0] - final["common"]["nn"][0],
        "late_delta": mean(
            r[1][0] - b["native"]["B"][0]
            for r, b in zip(rec["checks"][-4:], base["records"][-4:], strict=True)
        ),
    }


def report(root):
    heads, early = [], []
    local, scores, summary, updates, direct, groups = [], [], [], [], [], []
    for opt in OPTS:
        samples, arrays = [], []
        for seed in SEEDS:
            run = json.loads((root / f"training_{opt}{seed}.json").read_bytes())
            mixed = json.loads((root / f"isolated_{opt}{seed}.json").read_bytes())
            early.append(early_learning(root, opt, seed, run))
            samples.extend(screen(root, opt, seed, run))
            scores.extend(learning(root, opt, seed, run))
            groups.extend(times(run, MAIN, opt, seed, 93))
            groups.extend(times(mixed, MIX, opt, seed, 32))
            meta, data = load(root, opt, seed)
            arrays.append(data)
        heads.extend(spikes(opt, arrays))
        local.extend(local_stats(opt, samples))
        updates.extend(replay(opt, meta, arrays))
        summary.extend(summarize(opt, scores, groups))
        direct.extend(layers(root, opt, run))
    for name, rows in zip(
        TABLES,
        (local, scores, summary, updates, direct, groups, heads, early),
        strict=True,
    ):
        write(root / name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=DEFAULT)
    report(p.parse_args().root)
