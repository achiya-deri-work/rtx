"""Pair E32 validation, gradient interventions and single-update routing effects."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_masked_e32_gradients as trace
from .report_e32_masked import OPTS, SEEDS, write

ARMS = ("mx", "nv", "all", "routed_dw", "dw", "dx", "out_dx", "route")
NEXT = (
    "all",
    "dw",
    "dx",
    "routed_dw",
    "route",
    "out_dx",
    "shared_dw",
    "qkv_dw",
    "out_dw",
    "nv",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(root, opt, seed, info, stem, key=None):
    trial = "learn" if key else "route"
    doc = json.loads(
        (root / f"{stem}_{opt}{seed}{'_' + key if key else ''}.json").read_bytes()
    )
    assert doc["meta"] == info["meta"]
    assert doc["replay"] == digest(root / f"{opt}{seed}.npz")
    assert doc["source"] == {
        f: digest(Path(__file__).with_name(f))
        for f in (f"{trial}_masked_e32_gradients.py", "masked_e32_gradients.py")
    }
    return doc


def learning(root, opt, seed, info, arms=ARMS):
    target = json.loads(
        (trace.CONTROL / f"mlm{seed}{opt}{OPTS.index(opt)}.json").read_bytes()
    )
    docs = {k: load(root, opt, seed, info, "learning", k) for k in arms}
    extra = docs["mx"]["extra"]
    assert extra["seed"] == 19874 and extra["targets"] == 157696
    assert (
        extra["stop"] - extra["start"] == 128 * 8192 and extra["start"] >= 8192 * 1500
    )
    rows = []
    curves = []
    for key, r in docs.items():
        assert r["key"] == key and r["extra"] == extra
        h = np.array(r["history"])
        assert h.shape == (1500, 3) and np.isfinite(h).all() and h[:, 2].min() > 0
        if key != "mx":
            assert r["rng"] == docs["nv"]["rng"]
            assert r["history"][0] == info["logs"][0][key]
        else:
            assert r["native"] == r["common"]
        base = {"opt": opt, "seed": seed, "key": key}
        if key in ("mx", "nv"):
            orig = "mx" if key == "mx" else "publish"
            assert r["history"] == target["history"][orig]
        for c, old in zip(r["checks"], target["checks"], strict=True):
            assert c["step"] == old["step"]
            if key in ("mx", "nv"):
                assert (
                    c["native"] == old["validation"][orig]
                    and c["common"] == old["common_mx"][orig]
                )
            curves.append(
                {
                    **base,
                    "step": c["step"],
                    "native": c["native"][0],
                    "accuracy": c["native"][1],
                    "common": c["common"][0],
                    "common_accuracy": c["common"][1],
                }
            )
        for c in [*r["checks"], r]:
            for readout in ("native", "common"):
                loss, acc = c[readout]
                assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        score = {}
        for readout in ("native", "common"):
            loss, acc = r[readout]
            ctrl = docs["nv"][readout]
            late = mean(
                v[readout][0] - w[readout][0]
                for v, w in zip(
                    r["checks"][-2:], docs["nv"]["checks"][-2:], strict=True
                )
            )
            score.update(
                {
                    readout: loss,
                    readout + "_accuracy": acc,
                    readout + "_gap": loss - docs["mx"][readout][0],
                    readout + "_delta": loss - ctrl[0],
                    readout + "_acc_pp": 100 * (acc - ctrl[1]),
                    readout + "_late": late,
                }
            )
        rows.append(
            {
                **base,
                **score,
                "clip_rate": np.mean(h[:, 2] > 1),
                "norm_p50": np.median(h[:, 2]),
                "norm_p95": np.quantile(h[:, 2], 0.95),
                "norm_max": h[:, 2].max(),
            }
        )
    return rows, curves, extra


def summarize(rows):
    for opt in OPTS:
        for k in ARMS:
            records = [r for r in rows if r["opt"] == opt and r["key"] == k]
            assert tuple(r["seed"] for r in records) == SEEDS
            out = {"opt": opt, "key": k}
            for f in records[0]:
                if f in ("opt", "key", "seed"):
                    continue
                x = [r[f] for r in records]
                out[f] = mean(x)
                if f.endswith(("_delta", "_late")):
                    out[f + "_sd"] = stdev(x)
                    out[f + "_wins"] = sum(v < 0 for v in x)
            yield out


def interactions(rows):
    for opt in OPTS:
        for seed in SEEDS:
            arms = {v["key"]: v for v in rows if v["opt"] == opt and v["seed"] == seed}
            for measure in (
                "native_delta",
                "common_delta",
                "native_late",
                "common_late",
            ):
                dw = arms["dw"][measure]
                dx = arms["dx"][measure]
                joint = arms["all"][measure]
                yield {
                    "opt": opt,
                    "seed": seed,
                    "measure": measure,
                    "dw": dw,
                    "dx": dx,
                    "joint": joint,
                    "nonadditive": joint - dw - dx,
                    "dw_given_dx": joint - dx,
                    "dx_given_dw": joint - dw,
                }


def routing(root, opt, seed, info, data):
    doc = load(root, opt, seed, info, "routes")
    targets = []
    paired = []
    target = json.loads(
        (trace.CONTROL / f"mlm{seed}{opt}{OPTS.index(opt)}.json").read_bytes()
    )
    for i, (row, step) in enumerate(zip(doc["rows"], trace.STEPS, strict=True)):
        assert row["step"] == step
        counts = np.array(row["targets"])
        assert counts.shape == (6, 32) and counts.min() >= 0 and counts.max() <= 1024
        assert (counts.sum(1) == 4928).all()
        for s in ("routed_gate", "routed_up", "routed_down"):
            w = data[i, 0, 0, -1, trace.SLICES[s]]
            for j in (0, 1):
                np.testing.assert_array_equal(counts[-1] == 0, w[:, j] == 0)
        base = {"opt": opt, "seed": seed, "step": step}
        for b, c in enumerate(counts, 1):
            targets.append(
                {
                    **base,
                    "block": b,
                    "zero": int((c == 0).sum()),
                    "minimum": c.min(),
                    "median": np.median(c),
                    "maximum": c.max(),
                    "effective": c.sum() ** 2 / (c**2).sum(),
                    "top4": np.sort(c)[-4:].sum() / c.sum(),
                }
            )
        assert tuple(t["mode"] for t in row["trials"]) == NEXT
        anchor = row["trials"][0]
        if step < 1500:
            native = row["trials"][-1]
            assert [native["loss"], native["accuracy"]] == target["history"]["publish"][
                step
            ][:2]
        for trial in row["trials"]:
            assert np.isfinite(trial["loss"]) and 0 <= trial["accuracy"] <= 1
            values = np.array(trial["metrics"])
            assert (
                values.shape == (6, 7)
                and np.isfinite(values).all()
                and values.min() >= 0
            )
            changes, full, replaced, masked, visible, _err, den = values.T
            assert np.all(
                (full <= changes)
                & (changes <= 8192)
                & (changes <= replaced)
                & (replaced <= 4 * changes)
            )
            assert np.all(
                (masked + visible == replaced)
                & (masked <= 4928)
                & (visible <= 27840)
                & (den > 0)
            )
            if trial["mode"] == "all":
                assert not values[:, :6].any()
            for block, v in enumerate([values.sum(0), *values]):
                n = 6 if block == 0 else 1
                paired.append(
                    {
                        **base,
                        "key": trial["mode"],
                        "block": block,
                        "changed": v[0] / (n * 8192),
                        "disjoint": v[1] / (n * 8192),
                        "lost": v[2] / (n * 32768),
                        "lost_masked": v[3] / (n * 4928),
                        "lost_visible": v[4] / (n * 27840),
                        "score_difference": np.sqrt(v[5] / v[6]),
                        "loss_delta": trial["loss"] - anchor["loss"],
                    }
                )
    return paired, targets


def route_summary(paired):
    for opt in OPTS:
        for window in ("first", "early", "late"):
            subset = [
                v
                for v in paired
                if v["opt"] == opt
                and {
                    "first": v["step"] == 1,
                    "early": v["step"] <= 64,
                    "late": v["step"] >= 384,
                }[window]
            ]
            for key in NEXT:
                for b in range(7):
                    entries = [v for v in subset if v["key"] == key and v["block"] == b]
                    assert len(entries) == {"first": 3, "early": 30, "late": 33}[window]
                    controls = [
                        v for v in subset if v["key"] == "nv" and v["block"] == b
                    ]
                    out = {"opt": opt, "window": window, "key": key, "block": b}
                    for f in (
                        "changed",
                        "disjoint",
                        "lost",
                        "lost_masked",
                        "lost_visible",
                        "score_difference",
                    ):
                        out[f] = np.median([v[f] for v in entries])
                    out["closer"] = sum(
                        int(a["lost"] < c["lost"])
                        for a, c in zip(entries, controls, strict=True)
                    )
                    out["states"] = len(entries)
                    yield out


def report(root):
    evidence = trace.report(root)
    rows = {k: [] for k in ("seeds", "curves", "routing", "targets")}
    windows = []
    for opt in OPTS:
        for seed in SEEDS:
            data, _, info = trace.read(root, opt, seed)
            trials, curves, extra = learning(root, opt, seed, info)
            routes, targets = routing(root, opt, seed, info, data)
            rows["seeds"].extend(trials)
            rows["curves"].extend(curves)
            rows["routing"].extend(routes)
            rows["targets"].extend(targets)
            windows.append(extra)
    assert all(w == windows[0] for w in windows)
    rows["summary"] = list(summarize(rows["seeds"]))
    rows["interactions"] = list(interactions(rows["seeds"]))
    rows["next"] = list(route_summary(rows["routing"]))
    for name, table in rows.items():
        write(root / (name + ".csv"), table)
    payload = {k: rows[k] for k in ("summary", "seeds", "next")}
    payload["stages"] = [r for r in evidence["stages"] if r["stage"] != "visible"]
    payload["blocks"] = evidence["blocks"]
    content = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("plot_e32_gradients.html").read_text()
    assert "<" not in content and template.count("__DATA__") == 1
    (root / "index.html").write_text(template.replace("__DATA__", content))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=trace.ROOT)
    report(p.parse_args().root)
