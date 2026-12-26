"""Verify the masked dense factorial and report learning independently of speed."""

import argparse
import csv
import json
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from . import report_rounding_width as wide
from . import report_situ_tokens as tokens
from . import report_width_trace as tracer
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ratio
from .report_masked_dense import SHAPES
from .report_situ_angle import digest, order

DEFAULT = wide.ROOT / "joint_rotation"
CONTROLS = {"mx": "mx", "s16": "nn", "n16": "nearest"}
NEW = {512: ("n1", "n2", "n4"), 1024: ("s1", "n1", "s4", "n4")}
TABLES = (
    "seeds",
    "groups",
    "summary",
    "interaction",
    "curves",
    "clock",
    "phases",
    "norms",
    "blocks",
)


def archive(width, opt, seed):
    if width == 512:
        return tokens.angle.DEFAULT / f"training_{opt}{seed}.json"
    return wide.DEFAULT / f"{opt}{seed}.json"


def verify(root, width, opt, seed):
    path = archive(width, opt, seed)
    ref = json.loads(path.read_bytes())
    r = json.loads((root / f"d{width}_{opt}{seed}.json").read_bytes())
    assert r["archive"] == digest(path) and r["width"] == width
    assert r["screen"] == digest(wide.ROOT / f"d{width}" / "plans.json")
    for f in ("opt", "seed", "device", "torch", "extra", "data", "validation", "init"):
        assert r[f] == ref[f]
    assert r["opt"] == opt and r["seed"] == seed and r["extra"]["targets"] == 157696
    assert "masked_situ_joint.py" in r["source"]
    for name, h in r["source"].items():
        base = Path("benchmarks")
        if name.startswith("experimental_"):
            base = Path("rtx")
        elif name in (
            "situ_partner_tile.py",
            "eden_dual_gradient.py",
            "situ_eden_adjoint.py",
        ):
            base = Path("rtx/kernels")
        wide.check_source(base / name, h)
    if width == 1024:
        wide.validate(ref, opt, seed)
        rng = ref["rng"]["nn"]
        result = ref["additional"]
    else:
        tokens.angle.sources(ref, "masked_situ_angle.py")
        rng = ref["final"]["rng"]
        result = ref["final"]
    assert rng == r["rng"]
    keys = tuple(CONTROLS) + NEW[width]
    assert set(r["history"]) == set(keys) == set(r["setup"]) == set(r["counts"])
    assert set(r["late"]) == set(NEW[width]) == set(r["final"])
    assert [c["step"] for c in r["checks"]] == [12, 140, 268, 396, 524]
    for c in r["checks"]:
        assert set(c["scores"]) == set(keys) and all(
            wide.valid(v) for v in c["scores"].values()
        )
    for k in keys:
        a = r["setup"][k]
        assert a["peak"] >= a["resident"] > 0 and a["seconds"] > 0
        expected = (
            {}
            if k == "mx"
            else dict.fromkeys(("x", "z", "gate", "dy"), 9 * SHAPES[width][1])
        )
        assert r["counts"][k] == expected
        arr = np.asarray(r["history"][k])
        assert arr.shape == (524 if k in CONTROLS else 1500, 3)
        assert np.isfinite(arr).all() and arr[:, 2].min() > 0
        if k != "mx":
            assert r["history"][k][0][:2] == r["history"]["s16"][0][:2]
        if k in CONTROLS:
            letter = CONTROLS[k]
            assert r["history"][k] == ref["history"][letter][:524]
            r["final"][k] = {f: result[f][letter] for f in ("native", "common")}
            r["history"][k] = ref["history"][letter]
            if width == 1024:
                steps = [
                    [v["step"], v["native"]]
                    for v in ref["rows"]
                    if v["key"] == letter and v["step"] >= 570
                ]
                assert (
                    r["checks"][0]["scores"][k] == ref["start_scores"]["native"][letter]
                )
            else:
                steps = [
                    [v["step"], v["scores"][letter]]
                    for v in ref["checks"]
                    if v["step"] >= 570
                ]
                assert r["checks"][0]["scores"][k] == ref["checks"][0]["scores"][letter]
            r["late"][k] = steps
        if width == 1024 or k not in CONTROLS:
            assert [t for t, _ in r["late"][k]] == list(range(570, 1501, 93))
    if width == 512:
        s = tokens.load(tokens.DEFAULT, opt, seed)
        for k in ("data", "init", "device", "validation", "extra", "torch"):
            assert s[k] == r[k]
        for k in ("1", "2", "4"):
            r["final"]["s" + k] = {v: s["final"][v][k] for v in ("native", "common")}
            r["history"]["s" + k] = s["history"][k]
            r["late"]["s" + k] = [
                [v["step"], v["scores"][k]] for v in s["checks"] if v["step"] >= 570
            ]
    for k, scores in r["final"].items():
        assert wide.valid(scores["native"]) and wide.valid(scores["common"])
        assert len(r["history"][k]) == 1500 and np.isfinite(r["history"][k]).all()
        assert r["late"][k][-1][0] == 1500 and all(
            wide.valid(v) for _, v in r["late"][k]
        )
    return r


def measured(r):
    w, opt, seed = r["width"], r["opt"], r["seed"]
    keys = tuple(CONTROLS) + NEW[w]
    assert len(r["rows"]) == 16 * len(keys)
    for g in range(4):
        rows = [x for x in r["rows"] if x["group"] == g]
        assert [x["key"] for x in rows] == order(keys, g, (seed + OPTS.index(opt)) % 2)
        med = {}
        phase = {}
        for key in keys:
            times = [x for x in rows if x["key"] == key]
            assert [t["step"] for t in times] == [
                12 + (4 * g + i) * 32 for i in range(1, 5)
            ]
            stack = np.asarray([x["phase_ms"] for x in times])
            assert (
                stack.shape == (4, 3) and np.isfinite(stack).all() and stack.min() > 0
            )
            phase[key] = np.median(stack, axis=0)
            med[key] = [median(x[f] for x in times) for f in ("wall_ms", "gpu_ms")]
            assert np.isfinite(med[key]).all() and min(med[key]) > 0
        for k, (ms, gpu) in med.items():
            if k != "mx":
                assert med["mx"][0] / ms == r["pairs"]["mx_to_" + k]["groups"][g]
            yield {
                "width": w,
                "opt": opt,
                "seed": seed,
                "mode": k,
                "group": g,
                "ms": ms,
                "gpu_ms": gpu,
                "forward_ms": phase[k][0],
                "backward_ms": phase[k][1],
                "opt_ms": phase[k][2],
                "fb_vs_mx": sum(phase["mx"][:2]) / sum(phase[k][:2]),
                "gap_ms": ms - med["mx"][0] / 1.30,
                "vs_mx": med["mx"][0] / ms,
                "vs_s16": med["s16"][0] / ms,
                "vs_n16": med["n16"][0] / ms,
            }


def contrast(scores, span):
    s, n = scores["s" + span], scores["n" + span]
    baseline = scores["s16"]
    return {
        "rotation": s - baseline,
        "rounding": scores["n16"] - baseline,
        "both": n - baseline,
        "rotation_given_nearest": n - scores["n16"],
        "nearest_given_short": n - s,
        "interaction": (n - s) - (scores["n16"] - baseline),
    }


def budgets(r):
    times = list(measured(r))
    result = {}
    for k in r["setup"]:
        if k == "mx":
            continue
        speed = ratio([t["vs_mx"] for t in times if t["mode"] == k])
        assert speed > 1
        result[k] = [12 + ceil((step - 12) / speed) for step in (756, 1128, 1500)]
    return result


def clock(root, r):
    w, opt, s = r["width"], r["opt"], r["seed"]
    doc = json.loads((root / f"clock_d{w}_{opt}{s}.json").read_bytes())
    assert (w, opt, s) == (doc["width"], doc["opt"], doc["seed"])
    assert doc["archive"] == digest(root / f"d{w}_{opt}{s}.json") and doc[
        "source"
    ] == digest(Path(__file__).with_name("clock_situ_joint.py"))
    steps = budgets(r)
    assert steps == doc["steps"]
    target = max(t[-1] for t in steps.values())
    mx = doc["scores"]
    assert mx["1500"]["extra"] == r["final"]["mx"]["native"]
    assert mx["1500"]["held"] == r["late"]["mx"][-1][1]
    assert all(wide.valid(data) for row in mx.values() for data in row.values())
    for k, times in steps.items():
        score, acc = r["final"][k]["native"]
        loss, base = mx[str(times[-1])]["extra"]
        held = dict(r["late"][k])
        late = mean(
            held[t][0] - mx[str(b)]["held"][0]
            for t, b in zip((756, 1128, 1500), times, strict=True)
        )
        yield {
            "width": w,
            "opt": opt,
            "seed": s,
            "mode": k,
            "mx_step": times[-1],
            "mx_loss": loss,
            "delta": score - loss,
            "acc_pp": 100 * (acc - base),
            "slowest_step": target,
            "slowest_delta": score - mx[str(target)]["extra"][0],
            "three_check_delta": late,
        }


def stability(norm):
    """Pre-clip global norms from independent training histories."""
    assert norm.shape == (1500,) and np.isfinite(norm).all() and norm.min() > 0
    for begin, end in ((1, 64), (65, 383), (384, 1500)):
        window = norm[begin - 1 : end]
        yield {
            "first": begin,
            "last": end,
            "median": np.median(window),
            "p95": np.quantile(window, 0.95),
            "max": window.max(),
            "clipped": int((window > 1).sum()),
        }


def stages():
    """Read the separate matched-state experiment on standard NVFP4."""
    with (wide.DEFAULT / "widths.csv").open() as src:
        rows = list(csv.DictReader(src))
    for w, opt in product(NEW, OPTS):
        for role in ("all", "qk", "v", "o", "situ"):
            by_stage = {
                r["stage"]: r
                for r in rows
                if (r["width"], r["optimizer"], r["role"]) == (str(w), opt, role)
            }
            keys = ("raw", "clip", "moment", "update")
            if opt == "muon":
                keys += ("look", "solve")
            yield {
                "width": w,
                "opt": opt,
                "role": role,
                **{k: float(by_stage[k]["relative"]) for k in keys},
                "norm_ratio": float(by_stage["update"]["norm_ratio"]),
                "raw_share": float(by_stage["raw"]["share"]),
                "share": float(by_stage["update"]["share"]),
            }


def blocks(w, opt):
    """Measure individual block and projection errors on identical states."""
    trials = []
    first_steps = first_fields = None
    for seed in SEEDS:
        if w == 512:
            meta, v = tracer.trace.read(tracer.trace.DEFAULT, opt, seed)
            assert meta["pairs"]["backward"] == ["shadow", "nv"]
            steps, fields = np.array(meta["steps"]), meta["fields"]
        else:
            steps, fields, v = tracer.read(wide.DEFAULT, opt, seed)
        if trials:
            assert np.array_equal(steps, first_steps) and fields == first_fields
        else:
            first_steps, first_fields = steps, fields
        trials.append(v[:, 0])
    values = np.stack(trials)
    heads = w // 64
    roles = ("q", "k", "v", "o", "gate", "up", "down")
    ends = np.cumsum([heads] * 3 + [1] * 4)
    assert values.shape[-3:-1] == (SHAPES[w][1], ends[-1])
    for window, mask in (("early", steps <= 64), ("late", steps >= 384)):
        for stage in ("raw", "update"):
            v = values[:, mask, fields.index(stage), ..., :3]
            total = v[..., 2].sum(axis=(-1, -2))
            assert (total > 0).all()
            grouped = np.stack(
                [part.sum(axis=-2) for part in np.split(v, ends[:-1], axis=-2)], axis=-2
            )
            share = (grouped[..., 2] / total[..., None, None]).mean(axis=(0, 1))
            assert np.isclose(share.sum(), 1.0)
            for i in range(share.shape[0]):
                ref, test, diff = np.moveaxis(grouped[:, :, i].sum(axis=-2), -1, 0)
                assert (ref > 0).all()
                yield {
                    "width": w,
                    "opt": opt,
                    "window": window,
                    "stage": stage,
                    "block": i + 1,
                    "relative": np.median(np.sqrt(diff / ref)),
                    "magnitude": np.median(np.sqrt(test / ref)),
                    "share": share[i].sum(),
                    **dict(zip(roles, share[i], strict=True)),
                }


def report(root):
    rows = {t: [] for t in TABLES}
    for w, opt in product(NEW, OPTS):
        rows["blocks"].extend(blocks(w, opt))
        for seed in SEEDS:
            r = verify(root, w, opt, seed)
            rows["groups"].extend(measured(r))
            rows["clock"].extend(clock(root, r))
            info = {"width": w, "opt": opt, "seed": seed}
            for f in ("native", "common"):
                data = {k: s[f][0] for k, s in r["final"].items()}
                for span in ("1", "2", "4") if w == 512 else ("1", "4"):
                    rows["interaction"].append(
                        {**info, "readout": f, "span": span, **contrast(data, span)}
                    )
            for k, s in r["final"].items():
                a = {**info, "mode": k}
                norm = np.asarray(r["history"][k])[:, 2]
                rows["norms"].extend({**a, **v} for v in stability(norm))
                for step, (loss, acc) in r["late"][k]:
                    rows["curves"].append(
                        {**a, "step": step, "loss": loss, "accuracy": acc}
                    )
                held = [v[0] for t, v in r["late"][k] if t in (756, 1128, 1500)]
                assert len(held) == 3
                rows["seeds"].append(
                    {
                        **a,
                        "loss": s["native"][0],
                        "accuracy": s["native"][1],
                        "common": s["common"][0],
                        "held": mean(held),
                        "delta": s["native"][0] - r["final"]["s16"]["native"][0],
                        "common_delta": s["common"][0] - r["final"]["s16"]["common"][0],
                        "vs_near": s["native"][0] - r["final"]["n16"]["native"][0],
                        "grad": median(norm),
                        "p95": np.quantile(norm, 0.95),
                        "max": max(norm),
                        "peak_mib": r["setup"][k]["peak"] / 2**20
                        if k in r["setup"]
                        else "",
                    }
                )
        for k in sorted(r["final"]):

            def pick(table, w=w, opt=opt, k=k):
                return [
                    v
                    for v in rows[table]
                    if (v["width"], v["opt"], v["mode"]) == (w, opt, k)
                ]

            t = pick("groups")
            s = pick("seeds")
            assert len(s) == 3 and len(t) == (12 if k in r["setup"] else 0)
            if t:
                rows["phases"].append(
                    {
                        "width": w,
                        "opt": opt,
                        "mode": k,
                        **{
                            label: median(v[label] for v in t)
                            for label in (
                                "ms",
                                "gpu_ms",
                                "forward_ms",
                                "backward_ms",
                                "opt_ms",
                                "gap_ms",
                            )
                        },
                        "fb_vs_mx": ratio([v["fb_vs_mx"] for v in t]),
                        "whole_vs_mx": ratio([v["vs_mx"] for v in t]),
                    }
                )
            rows["summary"].append(
                {
                    "width": w,
                    "opt": opt,
                    "mode": k,
                    **{
                        f: mean(v[f] for v in s)
                        for f in (
                            "loss",
                            "accuracy",
                            "common",
                            "held",
                            "delta",
                            "common_delta",
                            "vs_near",
                        )
                    },
                    "sd": stdev(v["delta"] for v in s),
                    "wins": sum(v["delta"] < 0 for v in s),
                    "beats_nearest": sum(v["vs_near"] < 0 for v in s),
                    "max_grad": max(v["max"] for v in s),
                    "peak_mib": max(v["peak_mib"] for v in s),
                    **{
                        f: ratio([v[f] for v in t]) if t else ""
                        for f in ("vs_mx", "vs_s16", "vs_n16")
                    },
                    "passed": sum(v["vs_mx"] >= 1.3 for v in t) if t else "",
                }
            )
    for k, data in rows.items():
        write(root / (k + ".csv"), data)

    template = Path(__file__).with_name("plot_situ_joint.html").read_text()
    data = {
        k: rows[k] for k in ("seeds", "clock", "phases", "summary", "norms", "blocks")
    }
    data["replay"] = list(stages())
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (root / "index.html").write_text(template.replace("/*DATA*/", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
