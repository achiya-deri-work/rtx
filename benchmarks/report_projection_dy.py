"""Verify full-stack projection dY transfer across dense and expert encoders."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from benchmarks.archive_sources import same_revision

from . import report_e32_projection_fit as e32
from . import report_masked_e128 as e128
from . import report_rounding_width as wide
from . import report_situ_angle as angle
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ORDERS, distribution, ratio

ROOT = e128.ROOT.parent / "projection_dy"
KEYS = ("mx", "nv", "dy")
MODELS = ("E32", "E128", "D512", "D1024")
STEPS = (12, 384, 756, 1128, 1500)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs(model, opt, seed, root):
    label = f"{opt}{seed}.json"
    if model == "E32":
        return e32.ROOT / f"stack_{label}", None
    if model == "E128":
        return root / label, e128.ROOT / label
    return (
        root / f"{model.lower()}_{label}",
        angle.DEFAULT / f"training_{label}"
        if model == "D512"
        else wide.DEFAULT / label,
    )


def verify_source(sources):
    for name, h in sources.items():
        assert Path(name).name == name
        base = Path("benchmarks")
        if name.startswith("experimental_"):
            base = Path("rtx")
        elif name in (
            "situ_partner_tile.py",
            "eden_dual_gradient.py",
            "situ_eden_adjoint.py",
        ):
            base = Path("rtx/kernels")
        assert same_revision(name, h, digest(base / name)), name


def verify_control(d, model, opt, seed, ref):
    if model == "E32":
        e32.evaluate(e32.ROOT, opt, seed)
        assert (d["meta"]["opt"], d["meta"]["seed"]) == (opt, seed)
        return
    assert (d["opt"], d["seed"]) == (opt, seed)
    assert set(d["history"]) == set(d["setup"]) == set(d["final"]) == set(KEYS)
    assert all(
        d["meta"][k] == ref[k]
        for k in ("device", "torch", "init", "validation", "data")
    )
    verify_source(d["sources"])
    if model == "E128":
        e128.verify(ref, opt, seed)
        assert {
            "train_e128_projection_dy.py",
            "d512_rotary.py",
            "situ_angle.py",
            "situ_projection_rng.py",
        } <= d["sources"].keys()
        assert d["calls"] == {"qkv": 36, "out": 36}
        assert d["meta"]["task"] == ref["task"] and d["meta"]["screen"] == ref["screen"]
        assert d["meta"]["params"] == ref["params"]
        assert d["counts"]["qkv"] == d["counts"]["o"] == 8 and d["counts"]["mx_dx"] == 4
        assert all(not x["repairs"] for x in d["final"].values())
        for k, label in (("mx", "A"), ("nv", "B")):
            scores = {r["step"]: r["native"] for r in ref["rows"] if r["arm"] == label}
            scores[12] = ref["start_scores"][label]
            assert d["history"][k] == ref["history"][label]
            assert all(r["scores"][k] == scores[r["step"]] for r in d["checks"])
        return
    width = int(model[1:])
    assert {
        "train_dense_projection_dy.py",
        "e32_projection_fit.py",
        "situ_angle.py",
    } <= d["sources"].keys()
    assert d["width"] == width and d["plan"] == digest(
        wide.ROOT / model.lower() / "plans.json"
    )
    assert d["extra"] == ref["extra"] and d["task"]["targets_per_step"] == 1232
    depth = 6 if width == 512 else 8
    for k in KEYS:
        assert d["counts"][k]["dy"] == (18 * depth if k == "dy" else 0)
        if k != "mx":
            assert (
                d["counts"][k]["situ"] == depth
                and d["counts"][k]["projections"] == 2 * depth
            )
    for k, label in (("mx", "mx"), ("nv", "nn")):
        assert d["history"][k] == ref["history"][label]
        if width == 512:
            scores = {r["step"]: r["scores"][label] for r in ref["checks"]}
            end = ref["final"]
        else:
            scores = {r["step"]: r["native"] for r in ref["rows"] if r["key"] == label}
            scores[12] = ref["start_scores"]["native"][label]
            end = ref["additional"]
        assert all(r["scores"][k] == scores[r["step"]] for r in d["checks"])
        assert all(d["final"][k][f] == end[f][label] for f in ("native", "common"))


def verify(d, model, opt, seed, ref):
    assert d["reverse"] == bool((seed + OPTS.index(opt)) % 2)
    assert [r["step"] for r in d["checks"]] == list(STEPS)
    verify_control(d, model, opt, seed, ref)
    n = 32768 if model == "E128" else 8192
    extra = d["extra"]
    assert extra["targets"] == 128 * (n // 512) * 77 and extra["seed"] == 19874
    assert extra["start"] >= 1500 * n and extra["stop"] - extra["start"] == 128 * n
    assert d["final"]["mx"]["native"] == d["final"]["mx"]["common"]
    assert d["final"]["nv"]["rng"] == d["final"]["dy"]["rng"]
    assert len(bytes.fromhex(d["final"]["dy"]["rng"])) == 32
    assert d["history"]["nv"][0][:2] == d["history"]["dy"][0][:2]
    assert d["history"]["nv"][0][2] != d["history"]["dy"][0][2]
    verify_measurements(d, model, seed, KEYS)


def verify_measurements(d, model, seed, keys, *, reused=False):
    """Check all pairwise orders and speeds, including larger policy sets."""
    rows = [r for r in d["rows"] if r["key"] in keys]
    assert len(rows) == 16 * len(keys)
    if model != "E32":
        assert len(d["rows"]) == 16 * len(keys)
    for k in keys:
        h = np.array(d["history"][k])
        assert h.shape == (1500, 3) and np.isfinite(h).all() and h[:, 2].min() > 0
        assert h[:, 0].min() > 0 and h[:, 1].min() >= 0 and h[:, 1].max() <= 1
        setup = d["setup"][k]
        assert setup["seconds"] > 0 and setup["peak"] >= max(0, setup["resident"])
        if not reused and (model != "E32" or seed == SEEDS[0]):
            assert setup["resident"] > 0
        for loss, acc in [r["scores"][k] for r in d["checks"]] + [
            d["final"][k][f] for f in ("native", "common")
        ]:
            assert 0 < loss < 100 and 0 <= acc <= 1
        samples = [r for r in rows if r["key"] == k]
        assert [r["step"] for r in samples] == list(range(105, 1501, 93))
        assert [r["group"] for r in samples] == [g for g in range(4) for _ in range(4)]
        for r in samples:
            t = [r["wall_ms"], r["gpu_ms"], *r["phase_ms"]]
            assert len(t) == 5 and np.isfinite(t).all() and min(t) > 0
    for a, b in combinations(keys, 2):
        rates = []
        for i, pattern in enumerate(ORDERS):
            if d["reverse"]:
                pattern = pattern.translate(str.maketrans("AB", "BA"))
            g = [r for r in rows if r["group"] == i and r["key"] in (a, b)]
            assert "".join("A" if r["key"] == a else "B" for r in g) == pattern
            rates.append(
                median(r["wall_ms"] for r in g if r["key"] == a)
                / median(r["wall_ms"] for r in g if r["key"] == b)
            )
        assert d["pairs"][f"{a}_to_{b}"] == {"groups": rates, "speed": ratio(rates)}


def validate_corpus(path, d, model):
    from .e32_masked import corrupt

    n = 32768 if model == "E128" else 8192
    a = np.load(path, mmap_mode="r")
    w = d["extra"]
    assert w["stop"] == len(a) - 16 * n
    raw = a[w["start"] : w["stop"]]
    assert sha256(raw).hexdigest() == w["bytes"]
    ids = corrupt(raw.reshape(-1, n // 512, 512), 19874)
    assert sha256(ids).hexdigest() == w["inputs"]


def measure(d, model, opt, seed, *, keys=KEYS):
    tag = {"model": model, "opt": opt, "seed": seed}
    results, windows, checks = [], [], []
    for k in keys:
        base = {**tag, "key": k}
        one = [r for r in d["rows"] if r["key"] == k]
        h = np.array(d["history"][k])
        x = d["final"][k]
        control = d["final"]["nv"]
        delta = [r["scores"][k][0] - r["scores"]["nv"][0] for r in d["checks"]]
        trial = {
            **base,
            "loss": x["native"][0],
            "acc": x["native"][1],
            "common": x["common"][0],
            "common_acc": x["common"][1],
            "delta": x["native"][0] - control["native"][0],
            "common_delta": x["common"][0] - control["common"][0],
            "acc_pp": 100 * (x["native"][1] - control["native"][1]),
            "gap": x["native"][0] - d["final"]["mx"]["native"][0],
            "common_gap": x["common"][0] - d["final"]["mx"]["native"][0],
            "readout": x["native"][0] - x["common"][0],
            "late_delta": mean(delta[-2:]),
            "clip_rate": np.mean(h[:, 2] > 1),
            "norm_p50": np.median(h[:, 2]),
            "norm_max": h[:, 2].max(),
            "setup_peak_mib": d["setup"][k]["peak"] / 2**20,
            "resident_mib": d["setup"][k]["resident"] / 2**20,
        }
        if model == "E32" and seed != SEEDS[0]:
            # Reusing captured storage does not remeasure setup allocations.
            trial["setup_peak_mib"] = trial["resident_mib"] = None
        for metric in ("gpu_ms", "wall_ms"):
            trial.update(distribution([r[metric] for r in one], metric))
        results.append(trial)
        for r, diff in zip(d["checks"], delta, strict=True):
            checks.append(
                {
                    **base,
                    "step": r["step"],
                    "seconds": sum(
                        t["wall_ms"] * 0.093 for t in one if t["step"] <= r["step"]
                    ),
                    "loss": r["scores"][k][0],
                    "accuracy": r["scores"][k][1],
                    "delta": diff,
                }
            )
        for i in range(4):
            g = [r for r in one if r["group"] == i]
            phase = np.median([r["phase_ms"] for r in g], axis=0)
            windows.append(
                {
                    **base,
                    "group": i,
                    "wall": median(r["wall_ms"] for r in g),
                    "gpu": median(r["gpu_ms"] for r in g),
                    **dict(zip(("fwd", "bwd", "opt_ms"), phase, strict=True)),
                }
            )
    for w in windows:
        for label in ("mx", "nv"):
            ctrl = next(
                x for x in windows if x["key"] == label and x["group"] == w["group"]
            )
            for f in ("wall", "bwd"):
                w[f + "_vs_" + label] = ctrl[f] / w[f]
    return results, windows, checks


def clock_e128(d, ref):
    # Use the archived validation values for the reproduced MX training
    # trajectory. Its timing comes entirely from this interleaved run.
    mx_scores = {r["step"]: r["native"] for r in ref["rows"] if r["arm"] == "A"}
    elapsed = {k: 0 for k in KEYS}
    clock = []
    for row in d["rows"]:
        k = row["key"]
        elapsed[k] += row["wall_ms"] * 0.093
        if k == "mx":
            clock.append((elapsed[k], row["step"]))
    for k in ("nv", "dy"):
        at, step = next(x for x in clock if x[0] >= elapsed[k])
        model = d["checks"][-1]["scores"][k]
        yield {
            "opt": d["opt"],
            "seed": d["seed"],
            "key": k,
            "seconds": elapsed[k],
            "mx_step": step,
            "mx_extra_s": at - elapsed[k],
            "loss": model[0],
            "mx_loss": mx_scores[step][0],
            "delta": model[0] - mx_scores[step][0],
            "acc_pp": 100 * (model[1] - mx_scores[step][1]),
        }


def summary(seeds, groups, *, models=MODELS, keys=KEYS, seed_ids=SEEDS):
    for model in models:
        for opt in OPTS:
            for k in keys:
                tag = {"model": model, "opt": opt, "key": k}

                def select(rows, tag=tag):
                    return [r for r in rows if all(r[f] == v for f, v in tag.items())]

                trials = select(seeds)
                g = select(groups)
                assert [r["seed"] for r in trials] == list(seed_ids) and len(g) == 12
                row = dict(tag)
                for f in (
                    "loss",
                    "acc",
                    "common",
                    "common_acc",
                    "acc_pp",
                    "delta",
                    "common_delta",
                    "late_delta",
                    "gap",
                    "common_gap",
                    "readout",
                    "clip_rate",
                ):
                    vals = [r[f] for r in trials]
                    row[f] = mean(vals)
                    if f.endswith(("delta", "gap")):
                        row[f + "_sd"] = stdev(vals)
                        row[f + "_wins"] = sum(v < 0 for v in vals)
                        # With three seeds these bound every leave-one-out mean.
                        row[f + "_two_min"] = mean(sorted(vals)[:2])
                        row[f + "_two_max"] = mean(sorted(vals)[-2:])
                for f in ("setup_peak_mib", "resident_mib", "norm_p50"):
                    row[f] = median(r[f] for r in trials if r[f] is not None)
                for f in ("wall", "gpu", "fwd", "bwd", "opt_ms"):
                    row[f] = median(r[f] for r in g)
                for f in ("wall_vs_mx", "wall_vs_nv", "bwd_vs_nv"):
                    vals = [r[f] for r in g]
                    row[f] = ratio(vals)
                    row[f + "_min"] = min(vals)
                    row[f + "_wins"] = int(sum(v > 1 for v in vals))
                row["pass_groups"] = sum(r["wall_vs_mx"] >= 1.30 for r in g)
                yield row


def report(root=ROOT, corpus=None):
    seeds, groups, curves, clock = [], [], [], []
    shared = {}
    for model in MODELS:
        for opt in OPTS:
            for seed in SEEDS:
                path, source = inputs(model, opt, seed, root)
                d = json.loads(path.read_bytes())
                ref = None
                if source:
                    assert d["archive"] == digest(source)
                    ref = json.loads(source.read_bytes())
                verify(d, model, opt, seed, ref)
                n = 32768 if model == "E128" else 8192
                for key, value in (
                    ((n, seed), d["meta"]["data"]),
                    ((n, "validation"), d["meta"]["validation"]),
                    ((n, "extra"), d["extra"]),
                    ((model, seed), d["meta"]["init"]),
                    ((opt, "gpu"), d["meta"]["device"]),
                    ("torch", d["meta"]["torch"]),
                ):
                    assert value == shared.setdefault(key, value), key
                if corpus and n not in shared:
                    validate_corpus(corpus, d, model)
                    shared[n] = True
                if corpus and opt == OPTS[0] and model in ("D1024", "E128"):
                    e128.verify_data(corpus, ref, n)
                if model == "E128":
                    clock.extend(clock_e128(d, ref))
                trials, times, steps = measure(d, model, opt, seed)
                seeds.extend(trials)
                groups.extend(times)
                curves.extend(steps)
    return {
        "seeds": seeds,
        "groups": groups,
        "checks": curves,
        "summary": list(summary(seeds, groups)),
        "clock_e128": clock,
    }


def render(tables):
    rows = {k: tables[k] for k in ("seeds", "summary", "checks")}
    template = Path(__file__).with_name("plot_projection_dy.html").read_text()
    return template.replace(
        "__DATA__", json.dumps(rows, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--corpus", type=Path)
    a = p.parse_args()
    tables = report(a.root, a.corpus)
    for name, rows in tables.items():
        write(a.root / (name + ".csv"), rows)
    (a.root / "index.html").write_text(render(tables))
